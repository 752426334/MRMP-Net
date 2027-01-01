import torch
from torch import nn
import torch.nn.functional as F
from CNNresnet_Transformer import map_real_lengths, make_key_padding_mask


class ECG_ProtoNet(nn.Module):
    def __init__(self, feature_extractor, device=None, num_proto=2,
                 num_class=7, d_model=32, pool_sizes=(2, 4, 6, 8, 16), t=2):
        super().__init__()
        self.device = device
        self.num_proto = num_proto
        self.num_class = num_class
        self.d_model = d_model
        self.total_proto_num = num_proto * num_class
        self.pool_sizes = tuple(pool_sizes)
        if not self.pool_sizes or any(q < 1 for q in self.pool_sizes):
            raise ValueError("pool_sizes must contain positive resolutions.")
        self.extract_feature_model = feature_extractor

        self.prototype_vectors = nn.Parameter(torch.randn(self.total_proto_num, d_model, 1))
        self.last_layer = nn.Linear(self.total_proto_num, num_class, bias=False)
        self._initialize_last_layer()

        self.t = t
        if device is not None:
            self.to(device)

    def _initialize_last_layer(self):

        with torch.no_grad():
            weights = self.last_layer.weight
            identity = (torch.arange(self.total_proto_num, device=weights.device)[None, :]
                        // self.num_proto == torch.arange(self.num_class, device=weights.device)[:, None])
            weights.copy_(torch.where(identity, 1.5, -0.8))

    def _spp(self, features, x_size=150, real_lens=None):
        B, D, M = features.shape
        feature_lengths = map_real_lengths(real_lens, B, x_size, M, features.device)
        valid = ~make_key_padding_mask(feature_lengths, M)
        features = features.masked_fill(~valid[:, None, :], 0.0)
        p = F.normalize(self.prototype_vectors.squeeze(-1), dim=1, eps=1e-8)
        scale_maxima, sim_maps, scale_masks, local_indices = [], [], [], []
        for q in self.pool_sizes:

            pooled = F.adaptive_avg_pool2d(features.unsqueeze(2), (1, q)).squeeze(2)

            scale_valid = F.adaptive_avg_pool2d(
                valid[:, None, None, :].float(), (1, q)
            ).squeeze(1).squeeze(1).eq(1)
            similarities = torch.einsum("bdq,pd->bpq", F.normalize(pooled, dim=1, eps=1e-8), p)

            masked = similarities.masked_fill(~scale_valid[:, None, :], -torch.inf)
            local_max, local_idx = masked.max(dim=-1)
            scale_maxima.append(local_max)
            local_indices.append(local_idx)
            sim_maps.append(masked)
            scale_masks.append(scale_valid)
        fused, best_scale = torch.stack(scale_maxima, dim=-1).max(dim=-1)
        best_local = torch.stack(local_indices, dim=-1).gather(-1, best_scale.unsqueeze(-1)).squeeze(-1)

        self.last_scale_masks = [m.detach() for m in scale_masks]
        self.last_best_scale = best_scale.detach()
        self.last_best_local = best_local.detach()
        return fused, sim_maps

    def forward(self, x, real_lens=None):
        features, _ = self.extract_feature_model(x, real_lens)
        B, D, M = features.shape
        valid_lengths = map_real_lengths(real_lens, B, x.size(-1), M, x.device)
        valid = ~make_key_padding_mask(valid_lengths, M)
        features = features.masked_fill(~valid[:, None, :], 0.0)

        fused, sim_maps = self._spp(features, x_size=x.size(-1), real_lens=real_lens)
        logits = self.last_layer(fused)
        return features, logits, logits.argmax(dim=1), fused, sim_maps
