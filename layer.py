import math

import torch
import torch.nn as nn

from aux_data.load_ico_order import level_data_dict


class ico_conv_layer(nn.Module):
    """
    1-ring convolution on an icosahedron-discretized sphere:

        y[v] = b + sum_{k=0..6} W_k x[neigh[v, k]]

    Input:  (B, in_ch, N)
    Output: (B, out_ch, N)
    """

    def __init__(self, in_ch, out_ch, level_idx):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        neigh = torch.as_tensor(level_data_dict[level_idx]["ico_order"], dtype=torch.long)  # (N, 7)
        self.num_neighbors = neigh.shape[1]
        flat = neigh * self.num_neighbors + torch.arange(self.num_neighbors)[None, :]
        self.register_buffer("gather_index", flat.reshape(-1), persistent=False)

        self.weight = nn.Linear(self.in_ch, self.num_neighbors * self.out_ch, bias=False)
        bound = 1.0 / math.sqrt(self.num_neighbors * self.in_ch)
        nn.init.uniform_(self.weight.weight, -bound, bound)
        self.bias_tensor = nn.Parameter(torch.zeros(1, out_ch, 1), requires_grad=True)

    def forward(self, x):
        b, _, n = x.shape
        z = self.weight(x.permute(0, 2, 1)).view(b, n * self.num_neighbors, self.out_ch)
        y = z[:, self.gather_index, :].view(b, n, self.num_neighbors, self.out_ch).sum(2)
        return y.permute(0, 2, 1) + self.bias_tensor


class ico_pool_layer(nn.Module):
    """
    Pooling on an icosahedron-discretized sphere using a 1-ring neighborhood.

    Input:  (B, C, N)
    Output: (B, C, (N + 6) / 4)
    """

    def __init__(self, level_idx, pooling_type="mean"):
        super().__init__()
        self.level_idx = level_idx
        self.pooling_type = pooling_type
        self.register_buffer(
            "neigh_orders",
            torch.as_tensor(level_data_dict[level_idx]["ico_order"], dtype=torch.long),
            persistent=False,
        )
        self.weight = nn.Linear(7, 1)

    def forward(self, x):
        _, _, n = x.shape
        num_nodes = int((n + 6) / 4)
        if self.pooling_type == "zero":
            return x[:, :, :num_nodes]

        neigh = self.neigh_orders[:num_nodes, :]
        x_n = x.permute(0, 2, 1)[:, neigh, :]  # (B, num_nodes, 7, C)

        if self.pooling_type == "mean":
            out = x_n.mean(dim=2)
        elif self.pooling_type == "max":
            out = x_n.max(dim=2)[0]
        elif self.pooling_type == "conv":
            out = self.weight(x_n.permute(0, 1, 3, 2)).squeeze(-1)
        else:
            raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

        return out.permute(0, 2, 1)


class ico_upconv_layer(nn.Module):
    """
    Upsampling from icosahedral level `level_idx` to `level_idx + 1`.

    Input:  (B, in_chs, N_coarse)
    Output: (B, out_chs, N_fine)
    """

    def __init__(self, in_chs, out_chs, level_idx, mode="interp"):
        super().__init__()
        target_level = level_idx + 1
        self.out_chs = out_chs
        self.mode = mode
        upconv_parent_indexs = level_data_dict[target_level]["upconv_top_index"]
        upconv_son_indexs = level_data_dict[target_level]["upconv_down_index"]

        if mode == "interp":
            self.register_buffer(
                "parent_pairs",
                torch.as_tensor(upconv_son_indexs // 7, dtype=torch.long).reshape(-1, 2),
                persistent=False,
            )
            self.weight = nn.Linear(in_chs, out_chs)
        else:
            self.register_buffer(
                "upconv_parent_indexs",
                torch.as_tensor(upconv_parent_indexs, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "upconv_son_indexs",
                torch.as_tensor(upconv_son_indexs, dtype=torch.long),
                persistent=False,
            )
            self.weight = nn.Linear(in_chs, out_chs * 7)
        self.conv = ico_conv_layer(out_chs, out_chs, target_level)

    def forward(self, x):
        b, c, n_coarse = x.shape
        if self.mode == "interp":
            v = self.weight(x.permute(0, 2, 1))          # (B, N_coarse, C_out)
            x_son = v[:, self.parent_pairs].mean(dim=2)  # (B, N_child, C_out)
            out = torch.cat([v, x_son], dim=1).permute(0, 2, 1)
            return self.conv(out)
        if self.mode == "zero":
            pad_n = int(n_coarse * 4 - 6) - n_coarse
            x = torch.cat((x, torch.zeros((b, c, pad_n), device=x.device, dtype=x.dtype)), dim=2)
            return self.conv(x)
        if self.mode == "conv":
            x = self.weight(x.permute(0, 2, 1)).view(b, -1, self.out_chs)
            x_parent = x[:, self.upconv_parent_indexs, :]
            x_son = x[:, self.upconv_son_indexs, :].view(b, -1, self.out_chs, 2).mean(dim=-1)
            return torch.cat([x_parent, x_son], dim=1).permute(0, 2, 1)
        raise ValueError(f"Unknown ico_upconv_layer mode: {self.mode}")


class SinusoidalEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=x.dtype) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Block(nn.Module):
    def __init__(self, in_ch, out_ch, conv_layer, *conv_params, norm_type="group", group_num=8):
        super().__init__()
        self.conv = conv_layer(in_ch, out_ch, *conv_params)
        if norm_type == "group":
            self.norm = nn.GroupNorm(min(group_num, out_ch), out_ch)
        elif norm_type == "batch":
            self.norm = nn.BatchNorm1d(out_ch, momentum=0.15, affine=True, track_running_stats=False)
        elif norm_type is None:
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")
        self.act = nn.ReLU()

    def forward(self, x, scale_shift=None):
        x = self.norm(self.conv(x))
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, conv_layer, *conv_params, norm_type="group", group_num=8):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch * 2))
        self.block1 = Block(in_ch, out_ch, conv_layer, *conv_params, norm_type=norm_type, group_num=group_num)
        self.block2 = Block(out_ch, out_ch, conv_layer, *conv_params, norm_type=norm_type, group_num=group_num)
        self.res_conv = conv_layer(in_ch, out_ch, *conv_params)

    def forward(self, x, time_emb=None):
        if time_emb is not None:
            scale_shift = self.time_mlp(time_emb).unsqueeze(-1).chunk(2, dim=1)
        else:
            scale_shift = None
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class GaussianSmoothingLayer(nn.Module):
    """
    Fixed (non-learnable) 1-ring Gaussian smoothing on the unit icosahedral sphere.

    Input/Output: (B, C, N)
    """

    def __init__(self, level_idx, sigma=0.05, eps=1e-12):
        super().__init__()
        self.level_idx = level_idx
        self.sigma = float(sigma)

        verts = level_data_dict[level_idx]["verts"]  # (N, 3)
        neigh = torch.as_tensor(level_data_dict[level_idx]["ico_order"], dtype=torch.long)  # (N, 7)

        verts_n = verts[neigh]  # (N, 7, 3)
        d = torch.linalg.norm(verts_n - verts.unsqueeze(1), dim=-1)  # (N, 7)
        w = torch.exp(-(d * d) / (2.0 * self.sigma ** 2 + eps))
        w = w / w.sum(dim=1, keepdim=True).clamp_min(eps)

        self.register_buffer("neigh_idx", neigh, persistent=False)
        self.register_buffer("weights", w, persistent=False)

    def forward(self, x):
        _, _, n = x.shape
        if n != self.neigh_idx.shape[0]:
            raise ValueError(
                f"GaussianSmoothingLayer(level={self.level_idx}) expected N={self.neigh_idx.shape[0]}, got {n}"
            )
        vals = x[:, :, self.neigh_idx]  # (B, C, N, 7)
        return (vals * self.weights.to(x.dtype).view(1, 1, n, -1)).sum(dim=-1)
