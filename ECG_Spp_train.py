import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from CNNresnet_Transformer import ResNet, map_real_lengths, make_key_padding_mask
from ECG_ProtoNet import ECG_ProtoNet


# ========== 论文训练参数 ==========
BATCH_SIZE = 32
NUM_EPOCHS = 1000
LR = 0.001
MAX_INPUT_LENGTH = 150  # 保留原本CSV读取长度；有效长度必须对应下采样后的序列。
NUM_CLASSES = 7
D_MODEL = 32
PER_NUM_PROTO = 2
POOL_SIZES = (2, 4, 6, 8, 16)
LAMBDA_1, LAMBDA_2, LAMBDA_3, LAMBDA_4 = 0.10, 0.12, 0.10, 0.07
K, DELTA, OMEGA = 3, 0.65, 1.06


# ========== 工具函数 ==========
def extract_number(filename):
    return int(os.path.splitext(filename)[0].split('_')[-1])


def distance(feature_1, feature_2):
    # 保留原有工具函数，论文的训练损失使用余弦相似度而非此欧氏距离。
    return torch.sqrt(torch.sum((feature_1 - feature_2) ** 2))


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_ecg_data(dir_path, max_length=MAX_INPUT_LENGTH, allow_missing_lengths=False):
    # 与原脚本一致，从已完成划分的CSV中读取单导联数据及类别。
    data_list, label_list, real_lens = [], [], []
    files_all = sorted([item for item in os.listdir(dir_path) if item.endswith('.csv')],
                       key=extract_number)
    if not files_all:
        raise ValueError(f"No CSV files in {dir_path}")
    for item in files_all:
        file_path = os.path.join(dir_path, item)
        with open(file_path, mode='r', encoding='utf-8-sig', newline='') as file:
            reader = csv.reader(file)
            header = next(reader)
            if not header or not header[0].startswith("signal_"):
                raise ValueError(f"Invalid label header: {file_path}")
            label = header[0].split('_', 1)[1]
            signal = np.asarray([float(row[0]) for row in reader if row], dtype=np.float32)

        if not len(signal) or not np.isfinite(signal).all():
            raise ValueError(f"Empty or non-finite signal: {file_path}")
        if len(header) > 1 and header[1].strip().startswith("real_len_"):
            real_len = int(header[1].strip().split("_")[-1])
        elif allow_missing_lengths:
            # 只有确认数据原本没有预填充时，才可使用整条CSV长度。
            real_len = len(signal)
        else:
            raise ValueError(f"Missing real_len in {file_path}; verify the original metadata.")

        if not 1 <= real_len <= len(signal):
            raise ValueError(f"Invalid real_len={real_len} in {file_path} "
                             f"with {len(signal)} rows; confirm the post-downsampling length.")
        # 保留原本150点上限，同时同步截断实际长度。
        real_len = min(real_len, max_length)
        # 固定150点输入，确保padding区域为零；动态真实长度掩码由共享网络生成。
        data = np.zeros(max_length, dtype=np.float32)
        data[:real_len] = signal[:real_len]
        data_list.append(data)
        label_list.append(label)
        real_lens.append(real_len)

    data_tensor = torch.from_numpy(np.stack(data_list)).unsqueeze(1)  # [N, 1, L]
    real_lens = torch.tensor(real_lens, dtype=torch.long)
    return data_tensor, label_list, real_lens


# ========== 五项损失：论文公式(14)-(20) ==========
def paper_losses(model, features, logits, labels, r_lens, input_length, criterion):
    B, D, M = features.shape

    # 原始有效长度映射到卷积及池化后的特征长度，不能直接用 r_lens 除特征和。
    feature_lengths = map_real_lengths(r_lens, B, input_length, M, features.device)
    valid = ~make_key_padding_mask(feature_lengths, M)
    feat_mean = (features.masked_fill(~valid[:, None, :], 0.0).sum(dim=-1)
                 / feature_lengths[:, None].to(features.dtype))
    prototypes = model.prototype_vectors.squeeze(-1)  # [P, D]
    p_class = torch.arange(model.total_proto_num, device=labels.device) // model.num_proto
    same = labels[:, None].eq(p_class[None, :])

    # 1. 标准交叉熵损失 L_cls。
    loss_classify = criterion(logits, labels)

    # 2. 余弦相似度 Triplet Loss，论文 margin omega=1.06。
    similarities = F.normalize(feat_mean, dim=1, eps=1e-8) @ F.normalize(prototypes, dim=1, eps=1e-8).T
    d_same = similarities.masked_fill(~same, -torch.inf).max(dim=1).values
    d_other = similarities.masked_fill(same, -torch.inf).max(dim=1).values
    cls_loss = F.relu(d_other - d_same + OMEGA).mean()

    # 3. 同类原型多样性：惩罚超出 delta=0.65 的余弦相似度。
    cls_protos = F.normalize(prototypes.reshape(model.num_class, model.num_proto, D),
                             dim=-1, eps=1e-8)
    proto_sims = cls_protos @ cls_protos.transpose(1, 2)
    off_diag = ~torch.eye(model.num_proto, dtype=torch.bool, device=features.device)
    proto_diversity_loss = F.relu(proto_sims[:, off_diag] - DELTA).mean()

    # 4. 分类层异类原型权重 L1 正则；每类L1和再对类别平均。
    neg_mask = torch.arange(model.num_class, device=features.device)[:, None].ne(p_class[None, :])
    loss_reg = (model.last_layer.weight.abs() * neg_mask).sum(dim=1).mean()

    # 5. 原型投影：当前 batch 内、同类 Top-K 最近特征的平均余弦距离。
    # 缺少同类候选的原型跳过；不足3个时选全部候选；按有效原型平均。
    # 与已经完成的文本/ECG训练修订版采用同一边界约定。
    projection_losses = []
    for p in range(model.total_proto_num):
        candidate_sims = similarities[same[:, p], p]
        if candidate_sims.numel():
            top_sims = candidate_sims.topk(min(K, candidate_sims.numel())).values
            projection_losses.append((1.0 - top_sims).mean())
    proto_sample_loss = (torch.stack(projection_losses).mean()
                         if projection_losses else prototypes.sum() * 0.0)

    loss = (loss_classify
            + LAMBDA_1 * cls_loss
            + LAMBDA_2 * proto_diversity_loss
            + LAMBDA_3 * loss_reg
            + LAMBDA_4 * proto_sample_loss)
    return loss, (loss_classify, cls_loss, proto_diversity_loss, loss_reg, proto_sample_loss)


# ========== 主程序 ==========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default=None, help="默认：dataset/Spp_ECG/<protocol>/ECG_train")
    parser.add_argument("--val-dir", default=None, help="默认：dataset/Spp_ECG/<protocol>/ECG_val")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--protocol", choices=["unspecified", "intra", "inter"], default="intra")
    parser.add_argument("--output-dir", default="checkpoint/ECG_spp_v2")
    parser.add_argument("--allow-missing-lengths", action="store_true")
    args = parser.parse_args()
    # 默认患者内；--protocol inter 自动切换患者间的数据和对应检查点。
    # unspecified 仅用于自定义数据/软件测试，不检查论文划分数量。
    dataset_dir = Path("dataset/Spp_ECG") / ("intra" if args.protocol == "unspecified" else args.protocol)
    args.train_dir = args.train_dir or str(dataset_dir / "ECG_train")
    args.val_dir = args.val_dir or str(dataset_dir / "ECG_val")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("重复随机种子，请检查。")
    if Path(args.train_dir).resolve() == Path(args.val_dir).resolve():
        raise ValueError("训练集和验证集不能使用同一目录。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 读取训练数据 ----
    data_tensor, label_list, real_lens = load_ecg_data(
        args.train_dir, allow_missing_lengths=args.allow_missing_lengths)
    # ---- 读取验证数据 ----
    data_val_tensor, label_val_list, real_val_lens = load_ecg_data(
        args.val_dir, allow_missing_lengths=args.allow_missing_lengths)

    # ---- 标签编码（只在训练集上拟合）----
    label_encoder = LabelEncoder()
    label_encoder.fit(label_list)
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"索引 {i}: 类别 {class_name}")
    label_tensor = torch.tensor(label_encoder.transform(label_list), dtype=torch.long)
    label_val_tensor = torch.tensor(label_encoder.transform(label_val_list), dtype=torch.long)
    num_classes = int(len(label_encoder.classes_))
    if num_classes != NUM_CLASSES or len(torch.unique(label_val_tensor)) != NUM_CLASSES:
        raise ValueError("论文规定七分类，训练集和验证集均应包含七类。")

    print("Train/Val:", len(label_list), len(label_val_list))
    expected = {"intra": (6862, 1470), "inter": (7070, 15242)}
    if args.protocol in expected and (len(label_list), len(label_val_list)) != expected[args.protocol]:
        raise ValueError(f"实际划分数量与论文 {args.protocol} 协议不一致。")

    # ---- 构建 DataLoader ----
    batch_size = BATCH_SIZE
    seq_len = data_tensor.shape[-1]
    train_dataset = TensorDataset(data_tensor, label_tensor, real_lens)
    val_dataset = TensorDataset(data_val_tensor, label_val_tensor, real_val_lens)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    for seed in args.seeds:
        set_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))
        # 每个随机种子创建独立模型，不自动载入旧版本实验的检查点。
        run_dir = Path(args.output_dir) / args.protocol / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
        checkpoint_path = run_dir / 'ECG_spp_best_v2.pth'
        latest_path = run_dir / 'ECG_spp_latest_v2.pth'

        # ---- 构建模型：复用已定稿的两个网络文件 ----
        feature_extractor = ResNet(
            batch_size=batch_size, data_type='waveform',
            num_heads=2, num_layers=1, num_class=num_classes, seq_len=seq_len)
        model = ECG_ProtoNet(
            feature_extractor=feature_extractor, device=device,
            num_proto=PER_NUM_PROTO, num_class=num_classes, d_model=D_MODEL,
            pool_sizes=POOL_SIZES, t=2).to(device)

        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
        criterion = nn.CrossEntropyLoss()
        print("Parameters:", sum(p.numel() for p in model.parameters()))

        # ---- 训练循环 ----
        best_accuracy = -1.0
        with (run_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(["epoch", "loss", "train_ACC", "val_ACC"])
            for epoch in range(NUM_EPOCHS):
                model.train()
                total_loss, correct, total = 0.0, 0, 0
                for inputs, labels, r_lens in train_loader:
                    inputs, labels, r_lens = inputs.to(device), labels.to(device), r_lens.to(device)

                    # 已确认 ECG_ProtoNet 的5个返回值保持不变。
                    features, logits, preds, m_sim, sim_maps = model(inputs, r_lens)
                    loss, _ = paper_losses(model, features, logits, labels, r_lens, inputs.size(-1), criterion)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * labels.size(0)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)

                train_acc = (correct / total) * 100
                train_loss = total_loss / total
                print(f"Seed {seed} | Epoch {epoch+1} | Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")

                # ---- 验证（不再把验证准确率写成测试准确率）----
                model.eval()
                correct_val, total_val = 0, 0
                with torch.no_grad():
                    for inputs, labels, r_lens in val_loader:
                        inputs, labels, r_lens = inputs.to(device), labels.to(device), r_lens.to(device)
                        _, logits, preds, _, _ = model(inputs, r_lens)
                        correct_val += (preds == labels).sum().item()
                        total_val += labels.size(0)
                val_acc = (correct_val / total_val) * 100
                print(f"Val Acc: {val_acc:.2f}%")
                writer.writerow([epoch+1, train_loss, train_acc/100, val_acc/100])
                log.flush()

                # ---- 保存验证集最优模型 ----
                improved = val_acc > best_accuracy
                if improved:
                    best_accuracy = val_acc
                state = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_accuracy': best_accuracy,  # 继续保留原先的百分数口径。
                    'accuracy': val_acc,
                    'val_accuracy': val_acc,
                    'seed': seed,
                    'protocol': args.protocol,
                    'class_names': label_encoder.classes_.tolist(),
                    'input_length': seq_len,
                    'pool_sizes': list(POOL_SIZES),
                    'd_model': D_MODEL,
                    'num_proto': PER_NUM_PROTO,
                    'num_classes': num_classes,
                }
                if improved:
                    torch.save(state, checkpoint_path)
                    print(f"saved best model: {checkpoint_path}")
                torch.save(state, latest_path)

        # 测试集评价留给后续用户提供的main文件，不使用验证集冒充测试结果。


if __name__ == '__main__':
    main()
