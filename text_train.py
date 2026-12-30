import argparse
import csv
import os
import pickle
import random
import string
from pathlib import Path
from functools import partial

import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

from CNNresnet_Transformer import map_real_lengths, make_key_padding_mask
from text_ProtoNet import Text_ProtoNet


# ================= 论文训练参数 =================
BATCH_SIZE = 32
NUM_EPOCHS = 1000
LR = 0.0005
EMBEDDING_SIZE = 300
D_MODEL = 128
MAX_LENGTH = 380
NUM_CLASSES = 6
PER_NUM_PROTO = 4
POOL_SIZES = (2, 4, 6, 8, 16)
LAMBDA_1, LAMBDA_2, LAMBDA_3, LAMBDA_4 = 0.10, 0.12, 0.10, 0.07
K, DELTA, OMEGA = 3, 0.65, 1.06


# ================= 1. 数据相关函数 =================
def collate_fn(batch, pad_idx=0, device="cpu", max_length=MAX_LENGTH, idx2word=None):
    """
    与原接口一致，返回 padded_seqs, labels, new_lengths, token_lists。
    截断到380 tokens，再动态填充到当前batch最长有效序列。
    """
    if pad_idx != 0:
        raise ValueError("公共特征提取器的padding_idx=0，请核对原词表。")
    sequences, labels, lengths = zip(*batch)
    trimmed, new_lengths, token_lists = [], [], []

    for seq, length in zip(sequences, lengths):
        seq = torch.as_tensor(seq, dtype=torch.long)
        length = int(length)
        if seq.ndim != 1 or not 1 <= length <= seq.numel():
            raise ValueError("Invalid real token length.")
        length = min(length, max_length)
        trimmed_seq = seq[:length]
        if (trimmed_seq == pad_idx).any():
            raise ValueError("真实token区域中包含padding ID，请检查预处理。")
        trimmed.append(trimmed_seq)
        new_lengths.append(length)
        if idx2word is not None:
            token_lists.append([idx2word.get(int(t), "<unk>") for t in trimmed_seq.tolist()])
        else:
            token_lists.append([str(int(t)) for t in trimmed_seq.tolist()])

    padded_seqs = pad_sequence(trimmed, batch_first=True, padding_value=pad_idx).to(device)
    labels = torch.tensor(labels, dtype=torch.long, device=device)
    new_lengths = torch.tensor(new_lengths, dtype=torch.long, device=device)
    return padded_seqs, labels, new_lengths, token_lists


def save_updated_embedding(model, full_vocab, save_dir="checkpoint"):
    """保留原工具函数；默认训练不会调用或覆盖事先生成的词向量。"""
    from gensim.models import KeyedVectors
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    matrix = model.extract_feature_model.embedding.weight.detach().cpu().numpy()
    np.save(save_dir / "full_embedding_matrix.npy", matrix)
    # 根据实际词表索引提取向量，而不是假定所有词表ID连续且从1开始。
    vocab_items = [(w, int(idx)) for w, idx in sorted(full_vocab.items(), key=lambda x: x[1]) if idx != 0]
    vectors = matrix[[idx for _, idx in vocab_items]]
    wv = KeyedVectors(vector_size=matrix.shape[1])
    wv.add_vectors([w for w, _ in vocab_items], vectors)
    wv.save_word2vec_format(str(save_dir / "word2vec_vectors.txt"), binary=False)


def english_tokenize(text):
    """原始简易分词工具，仅用于旧工作流兼容；正式训练直接读取已预处理token文件。"""
    from nltk.tokenize import word_tokenize
    text = ' '.join(text.replace('\n', ' ').replace('\r', ' ').split())
    return [token for token in word_tokenize(text) if token not in string.punctuation]


class TextDataset(Dataset):
    def __init__(self, texts, labels, real_lengths):
        if not len(texts) == len(labels) == len(real_lengths):
            raise ValueError("文本、标签及真实长度数量不一致。")
        self.texts = texts
        self.labels = labels
        self.real_lengths = real_lengths

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.texts[idx], int(self.labels[idx]), int(self.real_lengths[idx])


def encode_with_full_vocab(sentences, vocab, max_length=MAX_LENGTH):
    """兼容原编码接口：使用已经确定的词表，不在验证集上重新拟合。"""
    unk_idx = vocab.get("<unk>", vocab.get("<UNK>"))
    if unk_idx is None:
        raise ValueError("词表缺少<unk>或<UNK>。")
    encoded_seqs, real_lengths = [], []
    for i, words in enumerate(sentences):
        seq = [vocab.get(w, unk_idx) for w in words]
        if max_length is not None:
            seq = seq[:max_length]
        if not seq:
            raise ValueError(f"Empty token sequence at sample {i}; confirm preprocessing policy.")
        if 0 in seq:
            raise ValueError(f"Padding ID occurs in effective token sequence {i}.")
        real_lengths.append(len(seq))
        encoded_seqs.append(torch.tensor(seq, dtype=torch.long))
    return encoded_seqs, real_lengths


def load_text_data(data_dir, split, full_vocab):
    root = Path(data_dir)
    with (root / f"{split}_tokens.txt").open(encoding="utf-8-sig") as f:
        words = [line.strip().split() for line in f]
    with (root / f"{split}_labels.txt").open(encoding="utf-8-sig") as f:
        labels = [int(line.strip()) for line in f]
    if not words or len(words) != len(labels):
        raise ValueError(f"{split}数据为空或文本与标签数量不一致。")
    if set(labels) != set(range(NUM_CLASSES)):
        raise ValueError(f"{split}必须包含论文的六个类别编号0~5。")
    sequences, lengths = encode_with_full_vocab(words, full_vocab, max_length=MAX_LENGTH)
    return TextDataset(sequences, labels, lengths)


# ================= 2. 五项损失：与ECG/图像文件一致 =================
def paper_losses(model, features_raw, logits, labels, real_len, input_length, criterion):
    B, D, M = features_raw.shape
    # 将原始真实长度映射到特征空间，仅对真实有效的特征位置平均。
    feature_lengths = map_real_lengths(real_len, B, input_length, M, features_raw.device)
    valid = ~make_key_padding_mask(feature_lengths, M)
    features_pool = (features_raw.masked_fill(~valid[:, None, :], 0.0).sum(dim=-1)
                     / feature_lengths[:, None].to(features_raw.dtype))

    prototypes = model.prototype_vectors.squeeze(-1)
    p_class = torch.arange(model.total_proto_num, device=labels.device) // model.num_proto
    same_mask = labels[:, None].eq(p_class[None, :])

    # 1. 分类交叉熵（不采用论文未报告的标签平滑）。
    loss_classify = criterion(logits, labels)

    # 2. 余弦相似度Triplet Loss，omega=1.06。
    sims = F.normalize(features_pool, dim=1, eps=1e-8) @ F.normalize(prototypes, dim=1, eps=1e-8).T
    max_same = sims.masked_fill(~same_mask, -torch.inf).max(dim=1).values
    max_other = sims.masked_fill(same_mask, -torch.inf).max(dim=1).values
    cls_loss = F.relu(max_other - max_same + OMEGA).mean()

    # 3. 类内原型多样性损失，delta=0.65。
    cls_protos = F.normalize(prototypes.reshape(model.num_class, model.num_proto, D), dim=-1, eps=1e-8)
    proto_sims = cls_protos @ cls_protos.transpose(1, 2)
    off_diag = ~torch.eye(model.num_proto, dtype=torch.bool, device=labels.device)
    proto_loss = F.relu(proto_sims[:, off_diag] - DELTA).mean()

    # 4. 分类层异类原型权重L1范数，各类别平均。
    neg_mask = torch.arange(model.num_class, device=labels.device)[:, None].ne(p_class[None, :])
    loss_reg = (model.last_layer.weight.abs() * neg_mask).sum(dim=1).mean()

    # 5. 同类别Top-K原型投影：当前batch中选相似度最高的K个同类特征。
    # 缺类跳过、少于K取全部，按有效原型平均。与ECG/图像训练代码一致。
    projection_losses = []
    for p in range(model.total_proto_num):
        candidates = sims[same_mask[:, p], p]
        if candidates.numel():
            top_sims = candidates.topk(min(K, candidates.numel())).values
            projection_losses.append((1.0 - top_sims).mean())
    proto_proj_loss = (torch.stack(projection_losses).mean()
                       if projection_losses else prototypes.sum() * 0.0)

    loss = (loss_classify
            + LAMBDA_1 * cls_loss
            + LAMBDA_2 * proto_loss
            + LAMBDA_3 * loss_reg
            + LAMBDA_4 * proto_proj_loss)
    return loss, (loss_classify, cls_loss, proto_loss, loss_reg, proto_proj_loss)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ================= 3. 主训练程序 =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="dataset/text")
    parser.add_argument("--vocab", default="checkpoint/full_vocab.pkl")
    parser.add_argument("--embedding-matrix", default="checkpoint/full_embedding_matrix.npy")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output-dir", default="checkpoint/text_spp_v2")
    parser.add_argument("--strict-paper-split", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("随机种子不能重复。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = BATCH_SIZE
    epochs = NUM_EPOCHS
    embedding_size = EMBEDDING_SIZE
    d_model = D_MODEL
    max_length = MAX_LENGTH
    per_num_proto = PER_NUM_PROTO
    pool_size = POOL_SIZES
    num_class = NUM_CLASSES

    # ---- 读取原已预处理的 token/标签文件，用固定训练词表 ----
    # 使用自己可信的本地pickle词表，必须与加载的词向量矩阵一致。
    with open(args.vocab, "rb") as f:
        full_vocab = pickle.load(f)
    embedding_matrix = np.load(args.embedding_matrix, allow_pickle=False)
    if embedding_matrix.ndim != 2 or embedding_matrix.shape[1] != embedding_size or not np.isfinite(embedding_matrix).all():
        raise ValueError("需要有限值的 [V,300] Word2Vec初始化矩阵。")
    if full_vocab.get("<pad>", full_vocab.get("<PAD>")) != 0:
        raise ValueError("共享网络要求padding ID为0。")
    if any(not isinstance(v, (int, np.integer)) or not 0 <= v < embedding_matrix.shape[0]
           for v in full_vocab.values()):
        raise ValueError("词表索引与词向量矩阵不匹配。")

    train_dataset = load_text_data(args.data_dir, "train", full_vocab)
    val_dataset = load_text_data(args.data_dir, "val", full_vocab)
    counts = (len(train_dataset), len(val_dataset))
    print("Train/Val:", counts)
    if counts != (13727, 1488):
        message = f"训练/验证样本数量{counts}与论文(13727,1488)不同，请确认数据版本。"
        if args.strict_paper_split:
            raise ValueError(message)
        print("WARNING:", message)

    # 动态填充仍到当前 batch 最长文本（最多380）；真实长度不变。
    # 对全部尺度无完整有效区域的极短样本，网络只在真实特征前缀上重新池化。
    for name, dataset in (("train", train_dataset), ("val", val_dataset)):
        if min(dataset.real_lengths) * max(pool_size) < max(dataset.real_lengths):
            print(f"NOTICE: {name}存在极短序列，可能触发仅对真实特征前缀的重池化。"
                  "该边界规则需在复现实验中明确记录。")

    collate = partial(collate_fn, pad_idx=0, max_length=max_length,
                      idx2word={v: k for k, v in full_vocab.items()})
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)

    for seed in args.seeds:
        set_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate,
                                  generator=torch.Generator().manual_seed(seed))

        # 每个随机种子新建独立模型，不自动加载带旧额外注意力/缩放参数的权重。
        run_dir = Path(args.output_dir) / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
        checkpoint_path = run_dir / "text_spp_best_v2.pth"
        latest_path = run_dir / "text_spp_latest_v2.pth"

        # ---- 构建模型，复用已经确认的文本原型网络及公共特征提取器 ----
        model = Text_ProtoNet(d_model=d_model, device=device, max_length=max_length,
                              embedding_size=embedding_size, num_proto=per_num_proto,
                              num_class=num_class, embedding_matrix=embedding_matrix,
                              batch_size=batch_size, pool_sizes=pool_size).to(device)

        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
        criterion = nn.CrossEntropyLoss()
        print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

        # ---- 模型训练 ----
        best_correct = -1
        best_accuracy = -1.0
        with (run_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(["epoch", "loss", "train_ACC", "val_loss", "val_ACC"])

            for epoch in range(epochs):
                model.train()
                train_total_loss, train_total_correct, train_total = 0.0, 0, 0
                for batch_idx, batch in enumerate(train_loader):
                    inputs, labels, real_len, _ = batch
                    inputs, labels, real_len = inputs.to(device), labels.to(device), real_len.to(device)

                    # 原forward五个返回值及batch_idx参数保持兼容。
                    features_raw, logits, predict, multi_scale_sim, sim_maps = model(inputs, real_len, batch_idx)
                    loss, _ = paper_losses(model, features_raw, logits, labels, real_len, inputs.size(-1), criterion)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_total_loss += loss.item() * labels.numel()
                    train_total_correct += (predict == labels).sum().item()
                    train_total += labels.numel()

                train_avg_loss = train_total_loss / train_total
                train_acc = 100 * train_total_correct / train_total

                # ---- 独立验证集选模；论文未描述的额外损失/温度缩放/调度器不再使用 ----
                model.eval()
                val_total_loss, val_current_correct, val_total = 0.0, 0, 0
                with torch.no_grad():
                    for batch_idx, batch in enumerate(val_loader):
                        inputs, labels, real_len, _ = batch
                        inputs, labels, real_len = inputs.to(device), labels.to(device), real_len.to(device)
                        _, logits, predict, _, _ = model(inputs, real_len, batch_idx)
                        val_total_loss += criterion(logits, labels).item() * labels.numel()
                        val_current_correct += (predict == labels).sum().item()
                        val_total += labels.numel()

                val_avg_loss = val_total_loss / val_total
                val_acc = 100 * val_current_correct / val_total
                print(f"Seed {seed} | Epoch {epoch+1} | 训练损失: {train_avg_loss:.4f} | "
                      f"训练ACC: {train_acc:.2f}% | 验证损失: {val_avg_loss:.4f} | 验证ACC: {val_acc:.2f}%")
                writer.writerow([epoch+1, train_avg_loss, train_acc/100, val_avg_loss, val_acc/100])
                log.flush()

                improved = val_current_correct > best_correct
                if improved:
                    best_correct = val_current_correct
                    best_accuracy = val_acc
                state = {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch + 1,
                    'best_correct': best_correct,  # 旧字段名保留，现表示验证集最佳正确数。
                    'current_correct': val_current_correct,
                    'best_accuracy': best_accuracy,  # 百分数，与ECG训练文件一致。
                    'val_accuracy': val_acc,
                    'accuracy': val_acc,
                    'prototypes': model.prototype_vectors.detach().cpu(),
                    'seed': seed,
                    'num_classes': num_class,
                    'num_proto': per_num_proto,
                    'd_model': d_model,
                    'pool_sizes': list(pool_size),
                    'max_length': max_length,
                    'embedding_size': embedding_size,
                }

                if improved:
                    torch.save(state, checkpoint_path)
                    print(f"saved best model: {checkpoint_path}")
                torch.save(state, latest_path)

        # 测试集评价留给后续main文件。本训练程序完全不读取测试集。


if __name__ == "__main__":
    main()
