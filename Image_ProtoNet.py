import torch
import torch.nn as nn
import torch.nn.functional as F
from CNNresnet_Transformer import map_real_lengths, make_key_padding_mask

def full_image_lengths(images):

    if images.ndim != 4:
        raise ValueError("Expected batched images [B,C,H0,W0].")
    return torch.full((images.size(0),), images.size(-2) * images.size(-1),
                      dtype=torch.long, device=images.device)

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

        self.extract_feature_model = feature_extractor

        self.prototype_vectors = nn.Parameter(
            torch.randn(self.total_proto_num, d_model, 1, 1), requires_grad=True
        )
        self.last_layer = nn.Linear(self.total_proto_num, num_class, bias=False)
        self._initialize_last_layer()

        self.t = t
        if device is not None:
            self.to(device)

    def _initialize_last_layer(self):

        with torch.no_grad():
            w = self.last_layer.weight
            pos_mask = (torch.arange(self.total_proto_num, device=w.device)[None, :]
                        // self.num_proto == torch.arange(self.num_class, device=w.device)[:, None])
            w.copy_(torch.where(pos_mask, 1.5, -0.8))

    def forward(self, x, real_lengths=None):
        H0, W0 = x.shape[-2:]
        features, _ = self.extract_feature_model(x)
        if isinstance(features, tuple):
            features = features[0]

        features = features.contiguous()
        B, D, H, W = features.shape
        if D != self.d_model:
            raise ValueError(f"Backbone feature dimension {D} != prototype dimension {self.d_model}.")
        P = self.total_proto_num

        self.last_mapped_real_lengths = None
        if self.use_masking:
            input_length = H0 * W0
            feature_length = H * W
            if real_lengths is None:

                real_lengths = full_image_lengths(x)
            real_lengths = torch.as_tensor(real_lengths, dtype=torch.long,
                                           device=features.device)

            if real_lengths.shape != (B,) or torch.any(real_lengths != input_length):
                raise ValueError("Fixed-size image real_lengths must equal H0*W0 for every sample.")
            mapped_lengths = map_real_lengths(
                real_lengths, B, input_length, feature_length, features.device)
            valid = (~make_key_padding_mask(mapped_lengths, feature_length)
                     ).reshape(B, 1, H, W)
            self.last_mapped_real_lengths = mapped_lengths.detach()
            features = features.masked_fill(~valid, 0.0)

        proto = F.normalize(self.prototype_vectors.reshape(P, D), p=2, dim=1, eps=1e-8)
        multi_scale_outputs = []
        sim_maps_list = []
        local_indices = []
        scale_masks = []

        for ps in self.pool_sizes:

            pooled = F.adaptive_avg_pool2d(features, (ps, ps))
            pooled_norm = F.normalize(pooled, p=2, dim=1, eps=1e-8)
            sim_map = torch.einsum('bdhw,pd->bphw', pooled_norm, proto)

            if self.use_masking:
                scale_valid = F.adaptive_avg_pool2d(valid.float(), (ps, ps)).squeeze(1).eq(1)
                sim_map = sim_map.masked_fill(~scale_valid[:, None, :, :], -torch.inf)
                scale_masks.append(scale_valid.detach())

            sim_maps_list.append(sim_map)
            sim_scale, local_idx = sim_map.flatten(2).max(dim=-1)
            multi_scale_outputs.append(sim_scale)
            local_indices.append(local_idx)

        multi_scale_sim, scale_indices = torch.stack(multi_scale_outputs, dim=0).max(dim=0)
        best_local = torch.stack(local_indices, dim=-1).gather(
            -1, scale_indices.unsqueeze(-1)).squeeze(-1)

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

        logits = self.last_layer(multi_scale_sim)
        predict = torch.argmax(logits, dim=1)

        return features, logits, predict, multi_scale_sim, sim_maps_list, best_coords
