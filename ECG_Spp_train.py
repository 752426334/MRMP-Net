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

BATCH_SIZE = 32
NUM_EPOCHS = 1000
LR = 0.001
MAX_INPUT_LENGTH = 150
NUM_CLASSES = 7
D_MODEL = 32
PER_NUM_PROTO = 2
POOL_SIZES = (2, 4, 6, 8, 16)
LAMBDA_1, LAMBDA_2, LAMBDA_3, LAMBDA_4 = 0.10, 0.12, 0.10, 0.07
K, DELTA, OMEGA = 3, 0.65, 1.06

def extract_number(filename):
    return int(os.path.splitext(filename)[0].split('_')[-1])

def distance(feature_1, feature_2):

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

    data_list, label_list, real_lens = [], [], []
    files_all = sorted([item for item in os.listdir(dir_path) if item.endswith('.csv')],
                       key=extract_number)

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

            real_len = len(signal)
        else:
            raise ValueError(f"Missing real_len in {file_path}; verify the original metadata.")

        if not 1 <= real_len <= len(signal):
            raise ValueError(f"Invalid real_len={real_len} in {file_path} "
                             f"with {len(signal)} rows; confirm the post-downsampling length.")

        real_len = min(real_len, max_length)

        data = np.zeros(max_length, dtype=np.float32)
        data[:real_len] = signal[:real_len]
        data_list.append(data)
        label_list.append(label)
        real_lens.append(real_len)

    data_tensor = torch.from_numpy(np.stack(data_list)).unsqueeze(1)
    real_lens = torch.tensor(real_lens, dtype=torch.long)
    return data_tensor, label_list, real_lens

def compute_losses(model, features, logits, labels, r_lens, input_length, criterion):
    B, D, M = features.shape

    feature_lengths = map_real_lengths(r_lens, B, input_length, M, features.device)
    valid = ~make_key_padding_mask(feature_lengths, M)
    feat_mean = (features.masked_fill(~valid[:, None, :], 0.0).sum(dim=-1)
                 / feature_lengths[:, None].to(features.dtype))
    prototypes = model.prototype_vectors.squeeze(-1)
    p_class = torch.arange(model.total_proto_num, device=labels.device) // model.num_proto
    same = labels[:, None].eq(p_class[None, :])

    loss_classify = criterion(logits, labels)

    similarities = F.normalize(feat_mean, dim=1, eps=1e-8) @ F.normalize(prototypes, dim=1, eps=1e-8).T
    d_same = similarities.masked_fill(~same, -torch.inf).max(dim=1).values
    d_other = similarities.masked_fill(same, -torch.inf).max(dim=1).values
    cls_loss = F.relu(d_other - d_same + OMEGA).mean()

    cls_protos = F.normalize(prototypes.reshape(model.num_class, model.num_proto, D),
                             dim=-1, eps=1e-8)
    proto_sims = cls_protos @ cls_protos.transpose(1, 2)
    off_diag = ~torch.eye(model.num_proto, dtype=torch.bool, device=features.device)
    proto_diversity_loss = F.relu(proto_sims[:, off_diag] - DELTA).mean()

    neg_mask = torch.arange(model.num_class, device=features.device)[:, None].ne(p_class[None, :])
    loss_reg = (model.last_layer.weight.abs() * neg_mask).sum(dim=1).mean()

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default=None, help="默认：dataset/Spp_ECG/<protocol>/ECG_train")
    parser.add_argument("--val-dir", default=None, help="默认：dataset/Spp_ECG/<protocol>/ECG_val")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--protocol", choices=["unspecified", "intra", "inter"], default="intra")
    parser.add_argument("--output-dir", default="checkpoint/ECG_spp_v2")
    parser.add_argument("--allow-missing-lengths", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path("dataset/Spp_ECG") / ("intra" if args.protocol == "unspecified" else args.protocol)
    args.train_dir = args.train_dir or str(dataset_dir / "ECG_train")
    args.val_dir = args.val_dir or str(dataset_dir / "ECG_val")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("重复随机种子，请检查。")
    if Path(args.train_dir).resolve() == Path(args.val_dir).resolve():
        raise ValueError("训练集和验证集不能使用同一目录。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_tensor, label_list, real_lens = load_ecg_data(
        args.train_dir, allow_missing_lengths=args.allow_missing_lengths)

    data_val_tensor, label_val_list, real_val_lens = load_ecg_data(
        args.val_dir, allow_missing_lengths=args.allow_missing_lengths)

    label_encoder = LabelEncoder()
    label_encoder.fit(label_list)
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"索引 {i}: 类别 {class_name}")
    label_tensor = torch.tensor(label_encoder.transform(label_list), dtype=torch.long)
    label_val_tensor = torch.tensor(label_encoder.transform(label_val_list), dtype=torch.long)
    num_classes = int(len(label_encoder.classes_))
    if num_classes != NUM_CLASSES or len(torch.unique(label_val_tensor)) != NUM_CLASSES:
        raise ValueError("训练集和验证集均应包含七类。")

    print("Train/Val:", len(label_list), len(label_val_list))

    batch_size = BATCH_SIZE
    seq_len = data_tensor.shape[-1]
    train_dataset = TensorDataset(data_tensor, label_tensor, real_lens)
    val_dataset = TensorDataset(data_val_tensor, label_val_tensor, real_val_lens)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    for seed in args.seeds:
        set_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))

        run_dir = Path(args.output_dir) / args.protocol / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
        checkpoint_path = run_dir / 'ECG_spp_best_v2.pth'
        latest_path = run_dir / 'ECG_spp_latest_v2.pth'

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

        best_accuracy = -1.0
        with (run_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(["epoch", "loss", "train_ACC", "val_ACC"])
            for epoch in range(NUM_EPOCHS):
                model.train()
                total_loss, correct, total = 0.0, 0, 0
                for inputs, labels, r_lens in train_loader:
                    inputs, labels, r_lens = inputs.to(device), labels.to(device), r_lens.to(device)

                    features, logits, preds, m_sim, sim_maps = model(inputs, r_lens)
                    loss, _ = compute_losses(model, features, logits, labels, r_lens, inputs.size(-1), criterion)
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

                improved = val_acc > best_accuracy
                if improved:
                    best_accuracy = val_acc
                state = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_accuracy': best_accuracy,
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

if __name__ == '__main__':
    main()
