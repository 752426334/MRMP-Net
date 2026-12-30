import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F

import CNNresnet_Transformer
from Image_ProtoNet import Image_ProtoNet


# ================= 论文训练参数 =================
BATCH_SIZE = 32
NUM_EPOCHS = 1000
LR = 0.001
IMAGE_SIZE = 64
D_MODEL = 512
NUM_PROTO = 3
POOL_SIZES = (2, 4, 6, 8, 16)
LAMBDA_1, LAMBDA_2, LAMBDA_3, LAMBDA_4 = 0.10, 0.12, 0.10, 0.07
K, DELTA, OMEGA = 3, 0.65, 1.06


# ================= 1. 数据增强与加载 =================
class ImageDataset(Dataset):
    def __init__(self, npz_path, split='train', image_size=64):
        # 保留原有 NPZ 数据读取及调用接口，不重新划分数据集。
        with np.load(npz_path, allow_pickle=False) as data:
            self.images = data[f'{split}_images']
            self.labels = data[f'{split}_labels']
        self.split = split
        if not len(self.images) or len(self.images) != len(self.labels):
            raise ValueError(f"Invalid or empty {split} partition: {npz_path}")

        if split == 'train':
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.2)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomVerticalFlip(0.2),
                transforms.RandomRotation(90),
                transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
                transforms.RandomGrayscale(p=0.1),
                # 论文明确含 blurring；旧代码缺少此项。p=.2、kernel=3、
                # sigma=(.1,2.0)为新实现的待确认配置，不声称是旧实验精确参数。
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
                ], p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.3)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        # 统一图像格式；区分uint8与0-1浮点图，避免把低像素值uint8图片错误放大。
        if img.ndim != 3:
            raise ValueError(f"Expected RGB image, got shape {img.shape}")
        if img.shape[-1] != 3 and img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        if img.shape[-1] != 3:
            raise ValueError(f"Expected three channels, got shape {img.shape}")
        if not np.isfinite(img).all() or img.min() < 0 or img.max() > 255:
            raise ValueError("Invalid image values")
        if np.issubdtype(img.dtype, np.floating) and img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        label = self.labels[idx]
        img = self.transform(img)
        return img, label


# ================= 2. 损失函数：论文公式(14)-(20) =================
def paper_losses(model, features, logits, labels, criterion):
    B, D, H, W = features.shape
    # 医学图像为固定尺寸，空间特征全部有效；不含序列padding。
    feat_mean = features.mean(dim=(2, 3))
    prototypes = model.prototype_vectors.reshape(model.total_proto_num, D)
    p_class = torch.arange(model.total_proto_num, device=labels.device) // model.num_proto
    same = labels[:, None].eq(p_class[None, :])

    # 1. 分类损失：标准交叉熵。
    loss_cls = criterion(logits, labels)

    # 2. 余弦Triplet：最大同类/异类原型相似度、omega=1.06。
    sims = F.normalize(feat_mean, dim=1, eps=1e-8) @ F.normalize(prototypes, dim=1, eps=1e-8).T
    max_same = sims.masked_fill(~same, -torch.inf).max(dim=1).values
    max_other = sims.masked_fill(same, -torch.inf).max(dim=1).values
    loss_triplet = F.relu(max_other - max_same + OMEGA).mean()

    # 3. 类内原型多样性：惩罚超过delta=0.65的余弦相似度。
    cls_protos = F.normalize(prototypes.reshape(model.num_class, model.num_proto, D),
                             dim=-1, eps=1e-8)
    proto_sims = cls_protos @ cls_protos.transpose(1, 2)
    off_diag = ~torch.eye(model.num_proto, dtype=torch.bool, device=features.device)
    loss_div = F.relu(proto_sims[:, off_diag] - DELTA).mean()

    # 4. 异类原型分类权重的L1范数，各类别平均。
    neg_mask = torch.arange(model.num_class, device=features.device)[:, None].ne(p_class[None, :])
    loss_reg = (model.last_layer.weight.abs() * neg_mask).sum(dim=1).mean()

    # 5. Top-K原型投影：仅在当前batch同类样本中寻找最相似的K个特征。
    # 统一沿用已确认 ECG / 文本实现中的边界规则：缺类跳过，
    # 不足K使用全部候选，并按有候选的原型取均值。
    projection_losses = []
    for p in range(model.total_proto_num):
        candidate_sims = sims[same[:, p], p]
        if candidate_sims.numel():
            nearest = candidate_sims.topk(min(K, candidate_sims.numel())).values
            projection_losses.append((1.0 - nearest).mean())
    loss_proj = (torch.stack(projection_losses).mean()
                 if projection_losses else prototypes.sum() * 0.0)

    loss = (loss_cls + LAMBDA_1 * loss_triplet
            + LAMBDA_2 * loss_div + LAMBDA_3 * loss_reg + LAMBDA_4 * loss_proj)
    return loss, (loss_cls, loss_triplet, loss_div, loss_reg, loss_proj)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    # DataLoader worker随机增强使用独立、可复现的种子。
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ================= 3. 主训练脚本 =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["derma", "path"], default="derma")
    parser.add_argument("--npz-path", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", default="checkpoint/Image_spp_v2")
    parser.add_argument("--strict-paper-split", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("随机种子不能重复。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = BATCH_SIZE
    num_epochs = NUM_EPOCHS
    image_size = IMAGE_SIZE
    if args.dataset == "derma":
        dataset_root = args.npz_path or 'dataset/DermaMNIST/dermamnist_64.npz'
        num_class = 7
        expected_counts = (7007, 1003)
    else:
        dataset_root = args.npz_path or 'dataset/PathMNIST/pathmnist_64.npz'
        num_class = 9
        expected_counts = (89996, 10004)

    # 加载训练/验证分区（固定划分跨种子复用，不读取测试集）。
    train_dataset = ImageDataset(dataset_root, 'train', image_size)
    val_dataset = ImageDataset(dataset_root, 'val', image_size)
    expected = set(range(num_class))
    if set(np.unique(train_dataset.labels).tolist()) != expected:
        raise ValueError("Training label set does not match the selected task.")
    if set(np.unique(val_dataset.labels).tolist()) != expected:
        raise ValueError("Validation label set does not match the selected task.")
    if (len(train_dataset), len(val_dataset)) != expected_counts:
        message = f"Train/val counts {len(train_dataset)}, {len(val_dataset)} differ from paper {expected_counts}"
        if args.strict_paper_split:
            raise ValueError(message)
        print("WARNING:", message)
    print(f"Detected {num_class} classes; train={len(train_dataset)}, val={len(val_dataset)}")

    for seed in args.seeds:
        set_seed(seed)
        # 每个种子独立模型及检查点。禁止自动加载含 alignment / temperature 的旧权重。
        run_dir = Path(args.output_dir) / args.dataset / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
        checkpoint_path = run_dir / f"Image_spp_{args.dataset}_v2_best_2.pth"
        latest_path = run_dir / f"Image_spp_{args.dataset}_v2_last_2.pth"

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed))
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed))

        feature_extractor = CNNresnet_Transformer.ResNet(
            batch_size=batch_size, data_type='Image', num_class=num_class)
        model = Image_ProtoNet(
            feature_extractor=feature_extractor, device=device, num_proto=NUM_PROTO,
            num_class=num_class, d_model=D_MODEL, pool_sizes=POOL_SIZES,
            use_masking=True).to(device)

        best_acc = -1.0
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
        criterion = nn.CrossEntropyLoss()
        print("Parameters:", sum(p.numel() for p in model.parameters()))

        # ---- 训练循环 ----
        with (run_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(["epoch", "loss", "train_ACC", "val_ACC"])
            for epoch in range(num_epochs):
                model.train()
                total_loss, correct, total = 0.0, 0, 0

                for imgs, labels in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device).long().reshape(-1)
                    # 保持原图像原型网络的六返回值接口。
                    features, logits, predict, multi_scale_sim, sim_maps, best_coords = model(imgs)
                    loss, _ = paper_losses(model, features, logits, labels, criterion)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * labels.size(0)
                    correct += (predict == labels).sum().item()
                    total += labels.size(0)

                train_acc = correct / total * 100
                train_loss = total_loss / total

                # ---- Validation ----
                # 论文未报告多方向TTA；按标准验证准确率选择最佳模型。
                model.eval()
                val_correct, val_total = 0, 0
                with torch.no_grad():
                    for imgs, labels in val_loader:
                        imgs, labels = imgs.to(device), labels.to(device).long().reshape(-1)
                        _, logits, _, _, _, _ = model(imgs)
                        val_correct += (logits.argmax(1) == labels).sum().item()
                        val_total += labels.size(0)

                val_acc = val_correct / val_total * 100
                print(f"Seed {seed} | Epoch {epoch+1} | Loss {train_loss:.4f} | "
                      f"Train Acc {train_acc:.2f}% | Val Acc {val_acc:.2f}%")
                writer.writerow([epoch+1, train_loss, train_acc/100, val_acc/100])
                log.flush()

                improved = val_acc > best_acc
                if improved:
                    best_acc = val_acc

                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,   # 原字段；以百分数表示。
                    'val_accuracy': val_acc,
                    'accuracy': val_acc,
                    'seed': seed,
                    'dataset': args.dataset,
                    'num_classes': num_class,
                    'num_proto': NUM_PROTO,
                    'd_model': D_MODEL,
                    'pool_sizes': list(POOL_SIZES),
                    'image_size': IMAGE_SIZE,
                    'use_masking': True,
                }

                torch.save(checkpoint, latest_path)
                if improved:
                    torch.save(checkpoint, checkpoint_path)
                    print(f"save new best: {checkpoint_path}")

        # 测试集评价由后续main文件负责，验证集不当作测试集。


if __name__ == '__main__':
    main()
