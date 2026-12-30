"""文本 MRMP-Net：保留原始接口，按最终论文实现 MS-RLPM。"""
import torch
from torch import nn
import torch.nn.functional as F
from CNNresnet_Transformer import ResNet, map_real_lengths, make_key_padding_mask


class Text_ProtoNet(nn.Module):
    def __init__(self, embedding_matrix, device=None, embedding_size=300,
                 num_proto=4, num_class=6, d_model=128, max_length=380,
                 pool_sizes=(2, 4, 6, 8, 16), batch_size=32, t=10.0):
        super().__init__()
        self.device = device
        self.num_proto = num_proto
        self.num_class = num_class
        self.d_model = d_model
        self.prototype_dim = d_model
        self.total_proto_num = num_proto * num_class
        self.pool_sizes = tuple(pool_sizes)
        self.max_length = max_length
        self.batch_size = batch_size
        if not self.pool_sizes or any(q < 1 for q in self.pool_sizes):
            raise ValueError("pool_sizes must contain positive resolutions.")
        if embedding_size != 300 or len(embedding_matrix.shape) != 2 or embedding_matrix.shape[1] != 300:
            raise ValueError("Paper configuration requires 300-dimensional word embeddings.")
        if d_model <= 0 or d_model % 4:
            raise ValueError("d_model must be positive and divisible by 4 for GroupNorm and attention.")
        self.embedding_matrix = embedding_matrix
        self.extract_feature_model = ResNet(
            batch_size=batch_size, data_type="text", max_length=max_length,
            embedding_size=embedding_size, d_model=d_model, num_heads=2,
            num_layers=1, num_class=num_class, embedding_matrix=embedding_matrix,
        )
        # 原始实现的原型形状、初始化、无偏置线性分类器保留。
        self.prototype_vectors = nn.Parameter(torch.randn(self.total_proto_num, d_model, 1))
        self.last_layer = nn.Linear(self.total_proto_num, num_class, bias=False)
        self._initialize_last_layer()
        # 保留旧构造参数 t 的调用兼容性，但 Eq.(11)/(13) 不使用相似度缩放。
        # 因此不再将其注册为可学习参数。
        self.t = t
        if device is not None:
            self.to(device)

    def _initialize_last_layer(self):
        # 文本原代码：类内 +1.0、类外 -0.5（不改成 ECG 的初始化）。
        with torch.no_grad():
            w = self.last_layer.weight
            same = (torch.arange(self.total_proto_num, device=w.device)[None, :] // self.num_proto
                    == torch.arange(self.num_class, device=w.device)[:, None])
            w.copy_(torch.where(same, 1.0, -0.5))

    def _spp(self, features, real_lens, x_size=None, mode="max"):
        B, D, M = features.shape
        if mode != "max":
            raise ValueError("Paper Eq.(9)/(11) requires maximum aggregation.")
        if x_size is None:
            x_size = M
        feature_lengths = map_real_lengths(real_lens, B, x_size, M, features.device)
        valid = ~make_key_padding_mask(feature_lengths, M)
        # Eq.(4): 特征级零掩码，不能用 -1e6 参加平均池化。
        features = features.masked_fill(~valid[:, None, :], 0.0)
        proto = F.normalize(self.prototype_vectors.squeeze(-1), dim=1, eps=1e-8)
        scale_maxima, sim_maps_list, scale_masks, local_indices = [], [], [], []
        # 论文结构维度 T×1；PyTorch 使用等价的 [B,D,1,T]，池化至 [1,q]。
        features_2d = features.unsqueeze(2)
        valid_2d = valid[:, None, None, :].float()
        # Eq.(7): 只允许整个池化区域完全有效。
        pool_masks = [
            F.adaptive_avg_pool2d(valid_2d, (1, q)).squeeze(1).squeeze(1).eq(1)
            for q in self.pool_sizes
        ]
        # 边界处理：若所有尺度均没有完整有效区域，仅该样本重新按真实特征前缀池化。
        # 保留原 batch 动态 padding 和真实长度；不把 padding 视为有效，也不修改 Q。
        # 该极短文本边界处理是新增实现，复现实验时需注明并验证。
        short_fallback = ~torch.stack([m.any(dim=1) for m in pool_masks], dim=1).any(dim=1)
        fallback_indices = short_fallback.nonzero(as_tuple=True)[0]
        fallback_rows = [(b, int(feature_lengths[b])) for b in fallback_indices.tolist()]
        for pool_size, scale_valid in zip(self.pool_sizes, pool_masks):
            # Eq.(6): 固定论文的 Q；不随机扰动、不额外对 pooled features dropout。
            pooled = F.adaptive_avg_pool2d(features_2d, (1, pool_size)).squeeze(2)
            if fallback_rows:
                fallback_pooled = torch.cat([
                    F.adaptive_avg_pool2d(features_2d[b:b+1, :, :, :length], (1, pool_size)).squeeze(2)
                    for b, length in fallback_rows
                ], dim=0)
                pooled = pooled.index_copy(0, fallback_indices, fallback_pooled)
                # 重池化输入只有真实特征，因此所有新的局部区域均有效。
                scale_valid = scale_valid | short_fallback[:, None]
            pooled = F.normalize(pooled, p=2, dim=1, eps=1e-8)
            # 保留原始矩阵乘法路径：相似度图 [B,P,q]。
            sim_map = torch.matmul(pooled.transpose(1, 2), proto.t()).transpose(1, 2)
            masked = sim_map.masked_fill(~scale_valid[:, None, :], -torch.inf)
            local_max, local_idx = masked.max(dim=-1)  # Eq.(9)
            scale_maxima.append(local_max)
            local_indices.append(local_idx)
            sim_maps_list.append(masked.detach())  # 与原调用保持 detached maps 约定
            scale_masks.append(scale_valid)
        has_valid = torch.stack([m.any(dim=1) for m in scale_masks], dim=1).any(dim=1)
        if not bool(has_valid.all()):
            raise ValueError("No fully valid pooling region after valid-prefix pooling.")
        fused, best_scale = torch.stack(scale_maxima, dim=-1).max(dim=-1)  # Eq.(11)
        best_local = torch.stack(local_indices, dim=-1).gather(-1, best_scale.unsqueeze(-1)).squeeze(-1)
        self.last_scale_masks = [m.detach() for m in scale_masks]
        self.last_best_scale = best_scale.detach()
        self.last_best_local = best_local.detach()
        self.last_feature_lengths = feature_lengths.detach()
        # 供原型定位和测试溯源；普通样本仍以 batch 特征长度为池化坐标。
        self.last_short_fallback = short_fallback.detach()
        self.last_pool_feature_lengths = torch.where(
            short_fallback, feature_lengths, torch.full_like(feature_lengths, M)
        ).detach()
        return fused, sim_maps_list

    def forward(self, x, real_lengths, batch_idx=None):
        # backbone 返回 [B,D,M] 特征和已经映射到特征空间的真实长度。
        features, feature_lengths = self.extract_feature_model(x, real_lengths)
        valid = ~make_key_padding_mask(feature_lengths, features.size(-1))
        features = features.masked_fill(~valid[:, None, :], 0.0)
        # 已由 backbone 完成长度映射；此处使用 M 作为输入尺度，避免重复缩放。
        multi_scale_sim, sim_maps_list = self._spp(
            features, real_lens=feature_lengths, x_size=features.size(-1)
        )
        # Eq.(13): 原始弦相似度直接通过无偏置分类器；不额外乘温度系数。
        logits = self.last_layer(multi_scale_sim)
        predict = torch.argmax(logits, dim=1)
        return features, logits, predict, multi_scale_sim, sim_maps_list
