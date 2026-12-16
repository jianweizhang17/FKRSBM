import argparse
import os
import random

import numpy as np
import torch

from dataloader import SurfaceDataset, build_scaler
from network import build_backbone
from sb_model import FKRSBMModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Run FKRSBM harmonization inference")

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--direction", type=str, default="forward", choices=["forward", "backward"])
    parser.add_argument("--input_csv_paths", nargs="+", type=str, required=True,
                        help="CSV file(s) listing cortical surface scans to harmonize")
    parser.add_argument("--data_header", type=str, default="data_path",
                        help="CSV column containing paths to ico-6 cortical surface maps")
    parser.add_argument("--output_path", type=str, default="harmonized_outputs.npz")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--sampler", type=str, default="sde", choices=["sde", "ode"],
                        help="Euler-Maruyama SDE (default) or probability-flow ODE")
    parser.add_argument("--sample_steps", type=int, default=None,
                        help="Override number of integration steps (default: checkpoint config)")
    parser.add_argument("--smoothing_sigma", type=float, default=None,
                        help="Override 1-ring surface Gaussian smoothing sigma (0 disables smoothing)")
    parser.add_argument("--no_ema", action="store_true",
                        help="Use raw weights instead of EMA shadow weights")
    parser.add_argument("--use_bf16", action="store_true",
                        help="Enable bfloat16 autocast on CUDA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})

    hemi = cfg.get("hemi", ckpt.get("hemi", "lh"))
    eps = float(cfg.get("eps", ckpt.get("eps", 0.005)))
    omega = float(cfg.get("omega", ckpt.get("omega", 2.0)))
    norm_mode = cfg.get("norm_mode", "log")
    data_range = tuple(cfg.get("data_range", [0.0, 3.0]))
    ema_decay = float(cfg.get("ema_decay", 0.999))
    start_level = int(cfg.get("unet_start_level", 6))
    time_dim = int(cfg.get("unet_time_dim", 128))
    hidden_dims = tuple(cfg.get("unet_hidden_dims", [32, 64, 128, 256]))
    pooling_type = cfg.get("unet_pooling_type", "mean")
    upsample = cfg.get("unet_upsample", "interp")

    sample_steps = int(cfg.get("sample_steps", 100) if args.sample_steps is None else args.sample_steps)
    smoothing_sigma = float(
        cfg.get("smoothing_sigma", 0.05) if args.smoothing_sigma is None else args.smoothing_sigma
    )

    dataset = SurfaceDataset(
        args.input_csv_paths,
        data_header=args.data_header,
        norm_mode=norm_mode,
        data_range=data_range,
    )
    print(f"Loaded {len(dataset)} scans ({hemi}) for {args.direction} harmonization.")

    fwd_net, bwd_net = build_backbone(
        in_ch=1,
        out_ch=1,
        start_level=start_level,
        hidden_dims=hidden_dims,
        time_dim=time_dim,
        pooling_type=pooling_type,
        upsample=upsample,
    )
    model = FKRSBMModel(
        fwd_net=fwd_net,
        bwd_net=bwd_net,
        eps=eps,
        omega=omega,
        hemi=hemi,
        device=args.device,
        ema_decay=ema_decay,
        smoothing_sigma=smoothing_sigma,
        start_level=start_level,
    )
    model.load_checkpoint(args.checkpoint)

    pred_scaled = model.translate(
        dataset.data,
        direction=args.direction,
        n_steps=sample_steps,
        batch_size=args.batch_size,
        use_ema=not args.no_ema,
        stochastic=(args.sampler == "sde"),
        use_bf16=args.use_bf16,
    )
    scaler = build_scaler(norm_mode)
    generated_suvr = np.clip(scaler.inverse_transform(pred_scaled), data_range[0], data_range[1]).astype(np.float32)

    out_dir = os.path.dirname(os.path.abspath(args.output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(
        args.output_path,
        direction=np.array(args.direction),
        hemi=np.array(hemi),
        input=dataset.raw.astype(np.float32),
        generated=generated_suvr,
        data_ids=np.array(dataset.data_ids, dtype=object),
    )
    print(f"Saved harmonized output: {args.output_path}")


if __name__ == "__main__":
    main()
