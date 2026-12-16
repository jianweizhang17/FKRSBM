import argparse
import os
import random

import numpy as np
import torch

from dataloader import PairedSampler, SurfaceDataset
from network import build_backbone
from sb_model import FKRSBMModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train FKRSBM for cortical surface harmonization")

    # Data
    parser.add_argument("--train_source_csv_paths", nargs="+", type=str, required=True)
    parser.add_argument("--train_target_csv_paths", nargs="+", type=str, required=True)
    parser.add_argument("--data_header", type=str, default="data_path",
                        help="CSV column containing paths to ico-6 cortical surface maps (.curv/.raw or .npy)")
    parser.add_argument("--hemi", type=str, default="lh", choices=["lh", "rh"])
    parser.add_argument("--norm_mode", type=str, default="log", choices=["log", "identity"])
    parser.add_argument("--data_min", type=float, default=0.0)
    parser.add_argument("--data_max", type=float, default=3.0)

    # FKRSBM endpoint reweighting & harmonic bridge
    parser.add_argument("--tilt_lambda", type=float, default=32.0,
                        help="Inverse entropic regularization strength lambda (0 -> uniform product coupling)")
    parser.add_argument("--uot_tau", type=float, default=0.05,
                        help="Target-marginal KL relaxation tau for semi-unbalanced OT (0 -> source-anchored tilt)")
    parser.add_argument("--uot_iters", type=int, default=200,
                        help="Number of log-domain generalized Sinkhorn iterations")
    parser.add_argument("--omega", type=float, default=2.0,
                        help="Mehler harmonic bridge stiffness on intra-ROI subspace (0 -> Brownian bridge)")
    parser.add_argument("--tail_boost", type=float, default=2.0,
                        help="Unsupervised tail-boosted source resampling weight alpha (0 -> uniform source sampling)")
    parser.add_argument("--no_importance_weight", action="store_true",
                        help="Disable inverse importance weighting for tail-boosted source sampling")

    # Optimization & bridge parameters
    parser.add_argument("--eps", type=float, default=0.005, help="Bridge diffusion scale")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_iters", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--sample_steps", type=int, default=100,
                        help="Default inference SDE integration steps saved in checkpoint config")
    parser.add_argument("--smoothing_sigma", type=float, default=0.05,
                        help="Default post-hoc 1-ring surface Gaussian smoothing sigma saved in checkpoint config")

    # Spherical U-Net backbone
    parser.add_argument("--unet_start_level", type=int, default=6)
    parser.add_argument("--unet_time_dim", type=int, default=128)
    parser.add_argument("--unet_hidden_dims", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--unet_pooling_type", type=str, default="mean", choices=["mean", "max", "conv", "zero"])
    parser.add_argument("--unet_upsample", type=str, default="interp", choices=["interp", "conv", "zero"])

    # Runtime & checkpointing
    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_range = (args.data_min, args.data_max)
    source_ds = SurfaceDataset(
        args.train_source_csv_paths,
        data_header=args.data_header,
        norm_mode=args.norm_mode,
        data_range=data_range,
    )
    target_ds = SurfaceDataset(
        args.train_target_csv_paths,
        data_header=args.data_header,
        norm_mode=args.norm_mode,
        data_range=data_range,
    )
    print(f"Loaded {len(source_ds)} source scans and {len(target_ds)} target scans ({args.hemi}).")

    sampler = PairedSampler(
        source=source_ds,
        target=target_ds,
        batch_size=args.batch_size,
        hemi=args.hemi,
        tilt_lambda=args.tilt_lambda,
        uot_tau=args.uot_tau,
        tail_boost=args.tail_boost,
        uot_iters=args.uot_iters,
        seed=args.seed,
    )

    fwd_net, bwd_net = build_backbone(
        in_ch=1,
        out_ch=1,
        start_level=args.unet_start_level,
        hidden_dims=tuple(args.unet_hidden_dims),
        time_dim=args.unet_time_dim,
        pooling_type=args.unet_pooling_type,
        upsample=args.unet_upsample,
    )
    print(f"Parameters per drift network: {sum(p.numel() for p in fwd_net.parameters()):,}")

    model = FKRSBMModel(
        fwd_net=fwd_net,
        bwd_net=bwd_net,
        eps=args.eps,
        omega=args.omega,
        hemi=args.hemi,
        device=args.device,
        ema_decay=args.ema_decay,
        smoothing_sigma=args.smoothing_sigma,
        start_level=args.unet_start_level,
    )
    optimizer = torch.optim.Adam(
        list(model.fwd.parameters()) + list(model.bwd.parameters()),
        lr=args.lr,
    )

    start_iter = 1
    if args.resume is not None:
        ckpt = model.load_checkpoint(args.resume, optimizer=optimizer)
        start_iter = int(ckpt.get("step", 0)) + 1
        print(f"Resumed from {args.resume} at iteration {start_iter}.")

    config = vars(args).copy()
    config["data_range"] = list(data_range)

    model.train(
        sampler=sampler,
        optimizer=optimizer,
        max_iters=args.max_iters,
        save_every=args.save_every,
        log_every=args.log_every,
        checkpoint_dir=args.checkpoint_dir,
        start_iter=start_iter,
        use_importance_weight=not args.no_importance_weight,
        config=config,
    )

    final_path = os.path.join(args.checkpoint_dir, "fkrsbm_final.pt")
    model.save_checkpoint(
        final_path,
        step=args.max_iters,
        optimizer=optimizer,
        config=config,
        src_anchor=sampler.src_anchor,
        tgt_anchor=sampler.tgt_anchor,
    )
    print(f"Saved final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
