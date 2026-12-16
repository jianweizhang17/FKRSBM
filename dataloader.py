import os

import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from fk_utils import (
    compute_tail_boost_probs,
    fit_kde_mode_anchor,
    semi_uot_cost_and_coupling,
)


class IdentityScaler:
    def transform(self, x):
        return np.asarray(x, dtype=np.float32)

    def inverse_transform(self, x):
        return np.asarray(x, dtype=np.float32)


class LogScaler:
    """x -> log(1 + x); compresses high SUVR tails into network space."""

    def transform(self, x):
        return np.log1p(np.asarray(x, dtype=np.float32))

    def inverse_transform(self, x):
        return np.expm1(np.asarray(x, dtype=np.float32))


def build_scaler(norm_mode="log"):
    if norm_mode == "log":
        return LogScaler()
    if norm_mode == "identity":
        return IdentityScaler()
    raise ValueError(f"Unknown norm_mode: {norm_mode}")


def load_surface_file(path):
    """Load a single cortical surface map (.npy or FreeSurfer morph/curv file) as float32 (V,)."""
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        return arr.reshape(-1)
    return fsio.read_morph_data(path).astype(np.float32)


class SurfaceDataset(Dataset):
    """
    Single-domain cortical surface SUVR dataset loaded from one or more CSV files.

    Expected CSV columns:
      - `data_id` (optional; falls back to basename of the file path)
      - `<data_header>` (default: `data_path`) containing paths to ico-6 surface files
    """

    def __init__(self, csv_paths, data_header="data_path", norm_mode="log", data_range=(0.0, 3.0)):
        if isinstance(csv_paths, str):
            csv_paths = [csv_paths]
        df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
        if data_header not in df.columns:
            raise ValueError(f"Column '{data_header}' not found in CSV columns: {list(df.columns)}")

        paths = df[data_header].astype(str).tolist()
        if "data_id" in df.columns:
            self.data_ids = df["data_id"].astype(str).tolist()
        else:
            self.data_ids = [os.path.basename(p) for p in paths]

        raw = np.stack([load_surface_file(p) for p in paths], axis=0)[:, None, :]  # (N, 1, V)
        raw = np.clip(raw, data_range[0], data_range[1])

        self.scaler = build_scaler(norm_mode)
        self.data_range = tuple(data_range)
        self.raw = raw                                       # clipped raw SUVR (N, 1, V)
        self.data = self.scaler.transform(raw).astype(np.float32)  # network space (N, 1, V)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            "x": torch.from_numpy(self.data[idx]),
            "raw": torch.from_numpy(self.raw[idx]),
            "data_id": self.data_ids[idx],
        }


class PairedSampler:
    """
    Semi-unbalanced entropic OT endpoint sampler with tail-boosted source resampling
    and inverse importance weights preserving the empirical source marginal pi_0.
    """

    def __init__(
        self,
        source,
        target,
        batch_size,
        hemi="lh",
        tilt_lambda=32.0,
        uot_tau=0.05,
        tail_boost=2.0,
        uot_iters=200,
        seed=0,
    ):
        self.source = source
        self.target = target
        self.batch_size = int(batch_size)
        self.hemi = hemi
        self.tilt_lambda = float(tilt_lambda)
        self.uot_tau = float(uot_tau)
        self.tail_boost = float(tail_boost)
        self.rng = np.random.RandomState(seed)

        n_s, n_t = len(source), len(target)
        self.src_anchor = fit_kde_mode_anchor(source.raw[:, 0], hemi)
        self.tgt_anchor = fit_kde_mode_anchor(target.raw[:, 0], hemi)

        _, P, W, Rs_centered = semi_uot_cost_and_coupling(
            source.raw[:, 0],
            target.raw[:, 0],
            self.src_anchor,
            self.tgt_anchor,
            hemi,
            tilt_lambda=self.tilt_lambda,
            tau=self.uot_tau,
            n_iter=uot_iters,
        )
        self.source_probs = compute_tail_boost_probs(Rs_centered, alpha=self.tail_boost)
        self.pair_cdf = np.cumsum(W, axis=1)
        self.pair_cdf[:, -1] = 1.0

        row_ess = 1.0 / np.sum(W ** 2, axis=1)
        tgt_m = P.sum(axis=0)
        tgt_ess = float(1.0 / np.sum(tgt_m ** 2))
        print(
            f"[PairedSampler] hemi={hemi} lambda={self.tilt_lambda} tau={self.uot_tau} "
            f"tail_boost={self.tail_boost} | "
            f"rowESS(med/p10)={np.median(row_ess):.1f}/{np.percentile(row_ess, 10):.1f} "
            f"tgtESS={tgt_ess:.1f}/{n_t}"
        )

    def importance_weights(self, src_indices):
        """Inverse sampling probability weights (1 / n_s) / nu(x_0) with expectation 1."""
        return (1.0 / len(self.source)) / self.source_probs[src_indices]

    def sample(self):
        si = self.rng.choice(len(self.source), size=self.batch_size, p=self.source_probs)
        u = self.rng.rand(self.batch_size)
        ti = np.array([int(np.searchsorted(self.pair_cdf[i], ui)) for i, ui in zip(si, u)], dtype=np.int64)
        ti = np.clip(ti, 0, len(self.target) - 1)

        x0 = torch.from_numpy(self.source.data[si])
        x1 = torch.from_numpy(self.target.data[ti])
        w = torch.from_numpy(self.importance_weights(si).astype(np.float32))
        return x0, x1, w
