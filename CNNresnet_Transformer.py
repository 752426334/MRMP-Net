import math

import torch
from torch import nn
import torch.nn.functional as F


def map_real_lengths(real_lengths, batch_size, input_length, feature_length, device):

    if input_length <= 0 or feature_length <= 0:
        raise ValueError("Input and feature lengths must be positive.")
    if real_lengths is None:
        return torch.full((batch_size,), feature_length, dtype=torch.long, device=device)
    lengths = torch.as_tensor(real_lengths, dtype=torch.long, device=device)
    if lengths.shape != (batch_size,):
        raise ValueError("real_lengths must have shape [B].")
    if torch.any((lengths < 1) | (lengths > input_length)):
        raise ValueError("real_lengths must be in [1, padded input length].")

    return torch.div(lengths * feature_length, input_length, rounding_mode="floor").clamp(1, feature_length)


def make_key_padding_mask(feature_lengths, feature_length):

    return torch.arange(feature_length, device=feature_lengths.device)[None, :] >= feature_lengths[:, None]


class one_D_BasicBlock_wareform(nn.Module):
    def __init__(self,in_planes,out_planes):
        super(one_D_BasicBlock_wareform, self).__init__()
        self.cn1=nn.Conv1d(in_planes,out_planes,kernel_size=5,bias=False,padding=2)
        # self.bn1 = nn.BatchNorm1d(num_features=out_planes)
        self.bn1=nn.GroupNorm(4,out_planes)
        self.relu1=nn.ReLU(inplace=True)
        self.cn2=nn.Conv1d(out_planes,out_planes,kernel_size=5,bias=False,padding=2)
        # self.bn2 = nn.BatchNorm1d(num_features=out_planes)
        self.bn2=nn.GroupNorm(4,out_planes)
        self.relu2 = nn.ReLU(inplace=True)
    def forward(self,x):
        out=self.cn1(x)
        out=self.bn1(out)
        out=self.relu1(out)
        out=self.cn2(out)
        out=self.bn2(out)
        out=self.relu2(out)
        return torch.add(x , out)  # 残差连接

class two_D_BasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, i):
        super(two_D_BasicBlock, self).__init__()

        if i == 1 or i == 2 :
            self.cn1 = nn.Conv2d(in_planes, out_planes, kernel_size=6, padding=2,stride=2,bias=False)
        else:
            self.cn1 = nn.Conv2d(in_planes, out_planes, kernel_size=5,padding=2, bias=False)
        # self.bn1 = nn.BatchNorm2d(num_features=out_planes)
        self.bn1 = nn.GroupNorm(4, out_planes)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.dropout1 = nn.Dropout2d(p=0.3)

        self.cn2 = nn.Conv2d(out_planes, out_planes, kernel_size=5,padding=2,bias=False)
        # self.bn2 = nn.BatchNorm2d(num_features=out_planes)
        self.bn2 = nn.GroupNorm(4, out_planes)
        self.dropout2 = nn.Dropout2d(p=0.3)

        if i == 1 or i == 2 :
            self.shortcut=nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(out_planes)
            )
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_planes)
            )

    def forward(self, x):
        out = self.cn1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.cn2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out+= self.shortcut(x)
        return out
class BasicBlock_text(nn.Module):
    def __init__(self,in_planes,out_planes,i,embedding_size):
        super(BasicBlock_text, self).__init__()
        if i==2 :
            self.cn1= nn.Conv1d(in_planes, out_planes, kernel_size=4, bias=False, padding="same",stride=1)
        else:
            self.cn1 = nn.Conv1d(in_planes, out_planes, kernel_size=4, bias=False, padding="same", stride=1)
        # self.bn1 = nn.BatchNorm1d(num_features=out_planes)
        self.bn1 = nn.GroupNorm(4, out_planes)
        self.relu1=nn.ReLU(inplace=True)
        if i==2 :
            self.cn2= nn.Conv1d(out_planes, out_planes, kernel_size=4, bias=False, padding="same",stride=1)
        else:
            self.cn2 = nn.Conv1d(out_planes, out_planes, kernel_size=4, bias=False, padding="same")
        # self.bn2 = nn.BatchNorm1d(num_features=out_planes)
        self.bn2 = nn.GroupNorm(4, out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()

        self.dropout = nn.Dropout1d(p=0.5)


        if i==2 :
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, out_planes, kernel_size=1, bias=False, padding=0,stride=1),
                # nn.BatchNorm1d(out_planes)
                nn.GroupNorm(4, out_planes)
            )
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, out_planes, kernel_size=1, bias=False),
                # nn.BatchNorm1d(out_planes))
                nn.GroupNorm(4, out_planes))

    def forward(self,x):
        out=self.cn1(x)
        out=self.bn1(out)
        out=self.relu1(out)
        out=self.dropout(out)
        out=self.cn2(out)
        out=self.bn2(out)
        out=self.relu2(out)
        out = self.dropout(out)
        out = out + self.shortcut(x)  # 残差连接
        return out  # 残差连接


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=700):
        super(PositionalEncoding, self).__init__()


        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数位置
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数位置
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)  # 不作为参数更新

    def forward(self, x):
        """
        x: (B, L, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return x

def infer_input_modality(x):

    if not isinstance(x, torch.Tensor):
        raise TypeError("Expected a batched torch.Tensor.")
    if x.ndim == 4:
        if x.size(1) != 3 or not x.is_floating_point():
            raise ValueError("Image input must be a floating-point RGB tensor [B,3,H,W].")
        if min(x.shape) <= 0:
            raise ValueError("Image input cannot contain empty dimensions.")
        return 2, "Image"
    if x.ndim == 3:
        if x.size(1) != 1 or not x.is_floating_point():
            raise ValueError("ECG input must be a floating-point tensor [B,1,L].")
        if min(x.shape) <= 0:
            raise ValueError("ECG input cannot contain empty dimensions.")
        return 1, "waveform"
    if x.ndim == 2:
        if x.dtype not in (torch.int32, torch.int64):
            raise ValueError("Text input must contain integer token IDs [B,L].")
        if min(x.shape) <= 0:
            raise ValueError("Text input cannot contain empty dimensions.")
        return 1, "text"
    raise ValueError(
        f"Unsupported input shape {tuple(x.shape)}; expected ECG [B,1,L], "
        "image [B,3,H,W], or text token IDs [B,L]."
    )


class ResNet(nn.Module):
    def __init__(self,
                 batch_size,
                 data_type=None,
                 d_model=None,
                 max_length=256,
                 num_heads=2,
                 num_layers=1,
                 num_class=8,
                 max_hw=256,
                 embedding_size=128,
                 embedding_matrix=None,
                 seq_len=None,
                 input_example=None,
                 ):
        super(ResNet, self).__init__()

        if input_example is not None:
            conv_dim, inferred_type = infer_input_modality(input_example)
            if data_type is not None and data_type != inferred_type:
                raise ValueError(
                    f"Configured modality {data_type!r} conflicts with "
                    f"input_example modality {inferred_type!r}."
                )
            data_type = inferred_type

            if data_type == "waveform" and seq_len is None:
                seq_len = input_example.size(-1)
            if data_type == "text" and d_model is None:
                d_model = 128
        else:
            if data_type not in ("waveform", "Image", "text"):
                raise ValueError(
                    "Provide a valid data_type or a batched input_example."
                )
            conv_dim = 2 if data_type == "Image" else 1
        self.data_type = data_type
        self.conv_dim = conv_dim


        if conv_dim == 1 and data_type == 'waveform':
            in_plane = out_plane = 32
            self.batch_size = batch_size
            self.cn1= nn.Conv1d(1,out_plane,kernel_size=5,bias=False,padding=1)
            self.block1=one_D_BasicBlock_wareform(in_plane,out_plane)
            self.block2=one_D_BasicBlock_wareform(in_plane, out_plane )
            self.block3=one_D_BasicBlock_wareform(in_plane, out_plane )
            self.block4=one_D_BasicBlock_wareform(in_plane, out_plane )
            self.block5 =one_D_BasicBlock_wareform(in_plane, out_plane)
            self.relu1=nn.ReLU(inplace=True)
            self.maxpool=nn.MaxPool1d(kernel_size=5,stride=2)

            # Transformer 部分
            self.embedding_size = out_plane  # Transformer 的输入维度
            self.seq_len = seq_len if seq_len is not None else max_length
            self.pos_embedding = nn.Parameter(torch.randn(1, self.seq_len, self.embedding_size))

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.embedding_size,
                nhead=num_heads,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

            self.fc1=nn.Linear(72*out_plane, 32)
            self.relu2=nn.ReLU(inplace=True)

            self.fc2 = nn.Linear(32, num_class)
        elif conv_dim == 2 and data_type == 'Image':
            self.batch_size = batch_size

            self.cn1 = nn.Conv2d(3, 32, kernel_size=1, padding=0)
            in_planes_list=[32,64,128,256,512]
            out_planes_list=[64,128,256,512,512]
            self.blocks = nn.Sequential()
            for i in range(0, len(in_planes_list)):
                self.blocks.add_module(f"block_{i}",
                                       two_D_BasicBlock(in_planes_list[i], out_planes_list[i], i))
                # self.blocks.add_module(f"dropout_{i}", nn.Dropout(0.3))
            self.relu1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

            self.embedding_dim = 512
            self.max_hw = max_hw


            self.pos_embedding = nn.Parameter(torch.randn(1, self.max_hw, self.embedding_dim))

            encoder_layer = nn.TransformerEncoderLayer(d_model=self.embedding_dim, nhead=4, batch_first=True,dim_feedforward=1024)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

            self.fc1 = nn.Linear(self.embedding_dim, 256)
            self.relu2 = nn.ReLU(inplace=True)
            self.fc2 = nn.Linear(256, num_class)



        elif conv_dim == 1 and data_type == 'text':
            self.max_length=max_length
            self.d_model=d_model
            self.embedding_dim = embedding_size
            self.num_heads = num_heads
            self.embedding = nn.Embedding.from_pretrained(
                embeddings=torch.tensor(embedding_matrix, dtype=torch.float32),
                padding_idx=0,
                freeze=True
            )
            in_planes_list=[128 ,128,128,128,128]
            out_planes_list=[128,128,128,128,d_model]

            self.cn1 = nn.Conv1d(300, in_planes_list[0], kernel_size=4, padding="same", bias=False)
            self.blocks=nn.Sequential()
            for i in range(0,len(in_planes_list)):
                self.blocks.add_module(f"block_{i}",BasicBlock_text(in_planes_list[i],out_planes_list[i],i,self.embedding_dim))
                self.blocks.add_module(f"dropout_{i}",nn.Dropout(0.3))

            self.relu1 = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool1d(kernel_size=1,stride=1,padding=0)
            self.dropout=nn.Dropout1d(p=0.5)

            self.positional_encoding = PositionalEncoding(d_model=d_model,max_len=1000)

            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=2,
                    batch_first=True,
                    dropout=0.5
                ),
                num_layers=1
            )

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                n = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m,nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self,x,real_lengths=None):

        conv_dim, modality = infer_input_modality(x)
        if (conv_dim, modality) != (self.conv_dim, self.data_type):
            raise ValueError(
                f"Input modality {modality!r} (Conv{conv_dim}d) does not match "
                f"the initialized {self.data_type!r} (Conv{self.conv_dim}d) model."
            )

        if conv_dim == 1 and modality == 'waveform':

            out=self.cn1(x)
            out=self.block1(out)
            out = self.block2(out)
            out = self.block3(out)
            out = self.block4(out)
            out = self.block5(out)
            out=self.relu1(out)
            out=self.maxpool(out)

            out = out.permute(0, 2, 1)

            L = out.size(1)
            if L > self.pos_embedding.size(1):
                raise ValueError("ECG feature length exceeds configured positional embedding capacity.")
            pos_emb = self.pos_embedding[:, :L, :]
            out = out + pos_emb

            feature_lengths = map_real_lengths(real_lengths, x.size(0), x.size(-1), L, x.device)
            key_padding_mask = make_key_padding_mask(feature_lengths, L)

            out = self.transformer(out, src_key_padding_mask=key_padding_mask)

            out = out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
            out = out.permute(0, 2, 1).contiguous()

            aux = out if out.size(-1) == 72 else F.adaptive_avg_pool1d(out, 72)
            out1 = aux.reshape(aux.size(0), -1)
            out1=self.fc1(out1)
            out1=self.relu2(out1)
            out1 = self.fc2(out1)
            return  out,out1
        elif conv_dim == 2 and modality == 'Image':
            out = self.cn1(x)
            out = self.blocks(out)
            out = self.relu1(out)
            out = self.maxpool(out)


            B, C, H, W = out.shape

            out = out.view(B, C, H * W).permute(0, 2, 1)  # -> [B, H*W, C]
            pos_embed = self.pos_embedding[:, :H * W, :]
            out = out + pos_embed

            out = self.transformer(out)
            out_2d = out.permute(0, 2, 1).view(B, C, H, W)
            out = out.mean(dim=1)

            out1 = self.fc1(out)
            out1 = self.relu2(out1)
            out1 = self.fc2(out1)

            return out_2d, out1

        elif conv_dim == 1 and modality == 'text':
            device = x.device
            embed = self.embedding(x)
            out = embed.permute(0,2,1)
            out = self.cn1(out)
            out = self.dropout(out)
            out = self.blocks(out)
            out = self.relu1(out)
            out = self.dropout(out)


            out = self.maxpool(out)

            out = out.permute(0,2,1)

            B, L_out, D = out.size()

            real_lengths = map_real_lengths(real_lengths, B, x.size(1), L_out, device)
            key_padding_mask = make_key_padding_mask(real_lengths, L_out)



            out = self.positional_encoding(out)
            out = self.transformer_encoder(out, src_key_padding_mask=key_padding_mask)
            out = out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

            out = out.permute(0, 2, 1)

            out1 = out.reshape(out.size(0), -1)

            return out , real_lengths
