import torch
import torch.nn as nn

from layer import (
    ResnetBlock,
    SinusoidalEmb,
    ico_conv_layer,
    ico_pool_layer,
    ico_upconv_layer,
)


class UNet(nn.Module):
    """
    Time-conditioned spherical U-Net (CUNet) on icosahedral cortical surface meshes.

    Sinusoidal time embeddings are mapped by a 2-layer SiLU MLP and injected into
    every residual block via FiLM scale/shift modulation.

    Forward:
        x : (B, in_ch, N)
        t : (B,) float in [0, 1]
    """

    def __init__(
        self,
        in_ch=1,
        out_ch=1,
        start_level=6,
        hidden_dims=(32, 64, 128, 256),
        time_dim=128,
        norm_type="group",
        group_num=8,
        pooling_type="mean",
        upsample="interp",
    ):
        super().__init__()
        hidden_dims = list(hidden_dims)
        n_levels = len(hidden_dims)
        self.start_level = start_level
        self.base_level = start_level - n_levels + 1
        levels = [start_level - i for i in range(n_levels)]  # fine -> coarse

        self.time_emb = nn.Sequential(
            SinusoidalEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder
        self.init_conv = ico_conv_layer(in_ch, hidden_dims[0], levels[0])
        self.downs = nn.ModuleList()
        for i in range(n_levels - 1):
            self.downs.append(
                nn.ModuleList(
                    [
                        ResnetBlock(
                            hidden_dims[i],
                            hidden_dims[i],
                            time_dim,
                            ico_conv_layer,
                            levels[i],
                            norm_type=norm_type,
                            group_num=group_num,
                        ),
                        ico_conv_layer(hidden_dims[i], hidden_dims[i + 1], levels[i]),
                        ico_pool_layer(levels[i], pooling_type=pooling_type),
                    ]
                )
            )

        mid = hidden_dims[-1]
        self.mid_block1 = ResnetBlock(
            mid, mid, time_dim, ico_conv_layer, levels[-1], norm_type=norm_type, group_num=group_num
        )
        self.mid_block2 = ResnetBlock(
            mid, mid, time_dim, ico_conv_layer, levels[-1], norm_type=norm_type, group_num=group_num
        )

        # Decoder
        self.ups = nn.ModuleList()
        for j in range(n_levels - 1):
            dim_in = hidden_dims[n_levels - 1 - j]
            dim_out = hidden_dims[n_levels - 2 - j]
            coarse_level = self.base_level + j
            fine_level = coarse_level + 1
            self.ups.append(
                nn.ModuleList(
                    [
                        ico_upconv_layer(dim_in, dim_in, coarse_level, mode=upsample),
                        ico_conv_layer(dim_in, dim_out, fine_level),
                        ResnetBlock(
                            dim_out * 2,
                            dim_out,
                            time_dim,
                            ico_conv_layer,
                            fine_level,
                            norm_type=norm_type,
                            group_num=group_num,
                        ),
                    ]
                )
            )
        self.last_conv = ico_conv_layer(hidden_dims[0], out_ch, levels[0])

    def forward(self, x, t):
        temb = self.time_emb(t.float())

        x = self.init_conv(x)
        skips = []
        for block, conv, pool in self.downs:
            x = block(x, temb)
            skips.append(x)
            x = pool(conv(x))

        x = self.mid_block1(x, temb)
        x = self.mid_block2(x, temb)

        for up, conv, block in self.ups:
            x = conv(up(x))
            x = torch.cat((x, skips.pop()), dim=1)
            x = block(x, temb)
        return self.last_conv(x)


def build_backbone(
    in_ch=1,
    out_ch=1,
    start_level=6,
    hidden_dims=(32, 64, 128, 256),
    time_dim=128,
    norm_type="group",
    group_num=8,
    pooling_type="mean",
    upsample="interp",
):
    """Build matched forward and backward spherical U-Net drift networks."""
    kwargs = dict(
        in_ch=in_ch,
        out_ch=out_ch,
        start_level=start_level,
        hidden_dims=hidden_dims,
        time_dim=time_dim,
        norm_type=norm_type,
        group_num=group_num,
        pooling_type=pooling_type,
        upsample=upsample,
    )
    return UNet(**kwargs), UNet(**kwargs)
