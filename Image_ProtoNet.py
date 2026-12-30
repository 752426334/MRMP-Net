import torch
import torch.nn as nn
import torch.nn.functional as F


class Image_ProtoNet(nn.Module):
    def __init__(self, feature_extractor, device=None, num_proto=3, num_class=7,
                 d_model=512, pool_sizes=(2, 4, 6, 8, 16), t=None, use_masking=True):
        super().__init__()
        self.device = device
        self.num_proto = num_proto
        self.num_class = num_class
        self.d_model = d_model
        self.total_proto_num = num_proto * num_class
        self.pool_sizes = tuple(pool_sizes)
        self.use_masking = use_masking
        if not self.pool_sizes or any(q < 1 for q in self.pool_sizes):
            raise ValueError("pool_sizes must contain positive resolutions.")

        # 共用已确定的 CNNresnet_Transformer 特征提取器，不新增局部注意力。
        self.extract_feature_model = feature_extractor

        # 保留原图像原型的形状 [P, D, 1, 1] 及初始化方式。
        self.prototype_vectors = nn.Parameter(
            torch.randn(self.total_proto_num, d_model, 1, 1), requires_grad=True
        )
        self.last_layer = nn.Linear(self.total_proto_num, num_class, bias=False)
        self._initialize_last_layer()

        # 旧接口 t 仅为兼容保留，不引入新的温度参数或相似度缩放。
        self.t = t
        if device is not None:
            self.to(device)

    def _initialize_last_layer(self):
        # 与原代码的 1.5 / -0.8 初始化保持一致。
        with torch.no_grad():
            w = self.last_layer.weight
            pos_mask = (torch.arange(self.total_proto_num, device=w.device)[None, :]
                        // self.num_proto == torch.arange(self.num_class, device=w.device)[:, None])
            w.copy_(torch.where(pos_mask, 1.5, -0.8))

    def forward(self, x):
        H0, W0 = x.shape[-2:]
        features, _ = self.extract_feature_model(x)
        if isinstance(features, tuple):
            features = features[0]
        # 统一内存布局，避免全有效掩码开关导致不同的浮点运算布局。
        features = features.contiguous()
        B, D, H, W = features.shape
        if D != self.d_model:
            raise ValueError(f"Backbone feature dimension {D} != prototype dimension {self.d_model}.")
        P = self.total_proto_num

        # 固定尺寸的医学图像全部有效；不向公共Transformer传入序列padding mask。
        # 保留论文定义的全有效特征掩码与尺度掩码，以便与 w/o Masking 消融对齐。
        if self.use_masking:
            valid = torch.ones((B, 1, H, W), dtype=torch.bool, device=features.device)
            features = features.masked_fill(~valid, 0.0)

        proto = F.normalize(self.prototype_vectors.reshape(P, D), p=2, dim=1, eps=1e-8)
        multi_scale_outputs = []
        sim_maps_list = []
        local_indices = []
        scale_masks = []

        for ps in self.pool_sizes:
            # 保留原代码的二维方形空间金字塔；ps为每轴输出分辨率。
            # 因而该尺度包含 ps*ps 个空间区域，而非 ps 个区域。
            pooled = F.adaptive_avg_pool2d(features, (ps, ps))
            pooled_norm = F.normalize(pooled, p=2, dim=1, eps=1e-8)
            sim_map = torch.einsum('bdhw,pd->bphw', pooled_norm, proto)

            if self.use_masking:
                scale_valid = F.adaptive_avg_pool2d(valid.float(), (ps, ps)).squeeze(1).eq(1)
                sim_map = sim_map.masked_fill(~scale_valid[:, None, :, :], -torch.inf)
                scale_masks.append(scale_valid.detach())

            sim_maps_list.append(sim_map)  # [B, P, ps, ps]，保留原返回接口。
            sim_scale, local_idx = sim_map.flatten(2).max(dim=-1)
            multi_scale_outputs.append(sim_scale)
            local_indices.append(local_idx)

        # 论文式(11)：对所有尺度取最大原型相似度。
        multi_scale_sim, scale_indices = torch.stack(multi_scale_outputs, dim=0).max(dim=0)
        best_local = torch.stack(local_indices, dim=-1).gather(
            -1, scale_indices.unsqueeze(-1)).squeeze(-1)

        # 保留原best_coords的5列接口及原中心映射：尺度序号、池化网格行/列、
        # 原图中心y/x。使用实际获胜尺度大小，避免逐样本逐原型循环。
        with torch.no_grad():
            pool_sizes = torch.as_tensor(self.pool_sizes, device=features.device)
            selected_size = pool_sizes[scale_indices]
            y_feat = torch.div(best_local, selected_size, rounding_mode='floor')
            x_feat = best_local % selected_size
            y_orig = (y_feat.float() + 0.5) * (float(H0) / selected_size.float())
            x_orig = (x_feat.float() + 0.5) * (float(W0) / selected_size.float())
            best_coords = torch.stack([scale_indices.float(), y_feat.float(), x_feat.float(),
                                       y_orig, x_orig], dim=-1)
            self.last_best_scale = scale_indices.detach()
            self.last_best_local = best_local.detach()
            self.last_scale_masks = scale_masks

        # 论文式(13)：分类器直接使用真实余弦相似度，不乘可学习温度系数。
        logits = self.last_layer(multi_scale_sim)
        predict = torch.argmax(logits, dim=1)

        # 完全保留原forward的六个返回值及顺序。
        return features, logits, predict, multi_scale_sim, sim_maps_list, best_coords
