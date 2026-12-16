"""
Core mathematical components of Feynman-Kac Reweighted Schrodinger Bridge Matching (FKRSBM):

1. Desikan-Killiany cortical ROI atlas utilities on ico-6 (40,962 vertices):
   - 29 lobar ROIs for regional SUVR summaries.
   - 35-ROI orthogonal projection H_par / H_perp = I - H_par separating
     ROI-level mean shifts from intra-ROI cortical topography.

2. Label-free endpoint reweighting via semi-unbalanced entropic optimal transport:
   - Per-ROI 1D Gaussian KDE bulk-mode anchor (2nd-85th percentile grid) removing
     tracer-specific baseline offsets without clinical labels or parametric mixtures.
   - Generalized log-domain Sinkhorn solver for:
       min_{P >= 0, P 1 = pi_0} <P, Phi_bio>
                                + (1 / lambda) KL(P || pi_0 x pi_1)
                                + tau KL(P^T 1 || pi_1).
   - Tail-boosted source resampling over mode-centered positive excursion.

3. Exact closed-form Mehler harmonic bridge on H_perp:
   - Brownian bridge on H_par (ROI-level tracer shift).
   - Exact Mehler / Doob h-transform harmonic bridge on H_perp with stiffness omega
     (reduces identically to the standard Brownian bridge as omega -> 0).
"""

import os

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from scipy.stats import gaussian_kde


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
AUX_DIR = os.path.join(ROOT_DIR, "aux_data")

LOBE_DICT = {
    "frontal": [
        "superiorfrontal",
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
        "lateralorbitofrontal",
        "medialorbitofrontal",
        "precentral",
        "paracentral",
        "frontalpole",
    ],
    "parietal": [
        "superiorparietal",
        "inferiorparietal",
        "supramarginal",
        "postcentral",
        "precuneus",
    ],
    "temporal": [
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
        "bankssts",
        "fusiform",
        "transversetemporal",
        "entorhinal",
        "temporalpole",
        "parahippocampal",
    ],
    "occipital": [
        "lateraloccipital",
        "lingual",
        "cuneus",
        "pericalcarine",
    ],
}
ROI_NAMES = sum(LOBE_DICT.values(), [])  # 29 lobar cortical ROIs

_label2annot = None
_roi_index_cache = {}


def _get_label2annot():
    global _label2annot
    if _label2annot is None:
        ct = scipy.io.loadmat(os.path.join(AUX_DIR, "annot_roi.mat"))["colortable"][0][0]
        _label2annot = {str(ct[2][i][0][0]): int(ct[3][i, -1]) for i in range(len(ct[2]))}
    return _label2annot


def roi_indices(hemi):
    """Return vertex-index arrays for the 29 lobar Desikan-Killiany ROIs on ico-6."""
    if hemi not in _roi_index_cache:
        label2annot = _get_label2annot()
        mask = np.fromfile(os.path.join(AUX_DIR, f"{hemi}_ico_6_roi_label.raw"), dtype=np.int32)
        _roi_index_cache[hemi] = [np.where(mask == label2annot[name])[0] for name in ROI_NAMES]
    return _roi_index_cache[hemi]


def roi_means(raw_suvr, hemi):
    """Compute (N, 29) regional mean SUVR values from (N, V) vertex maps."""
    raw_suvr = np.asarray(raw_suvr)
    idx = roi_indices(hemi)
    return np.stack([raw_suvr[:, ix].mean(axis=1) for ix in idx], axis=1)


class ROIProjector(nn.Module):
    """
    Exact orthogonal projection H_par onto piecewise-constant functions over all
    35 Desikan-Killiany ROI labels on ico-6, and its complement H_perp = I - H_par.
    """

    def __init__(self, hemi):
        super().__init__()
        mask = np.fromfile(os.path.join(AUX_DIR, f"{hemi}_ico_6_roi_label.raw"), dtype=np.int32)
        uniq, inv = np.unique(mask, return_inverse=True)
        counts = np.bincount(inv).astype(np.float32)
        self.n_rois = len(uniq)
        self.register_buffer("inv", torch.from_numpy(inv.astype(np.int64)), persistent=False)
        self.register_buffer("inv_counts", torch.from_numpy(1.0 / counts), persistent=False)

    def proj_par(self, x):
        """x: (B, C, V) -> H_par(x) of shape (B, C, V)."""
        b, c, v = x.shape
        idx = self.inv.view(1, 1, v).expand(b, c, v)
        sums = torch.zeros(b, c, self.n_rois, device=x.device, dtype=x.dtype)
        sums.scatter_add_(2, idx, x)
        means = sums * self.inv_counts.to(x.dtype).view(1, 1, -1)
        return means.gather(2, idx)

    def decompose(self, x):
        xp = self.proj_par(x)
        return xp, x - xp


def fit_kde_mode_anchor(raw_suvr, hemi):
    """
    Estimate non-parametric per-ROI 1D Gaussian KDE bulk modes on training raw SUVR (N, V).

    Each ROI density is estimated with Scott's bandwidth rule and maximized on a
    256-point grid spanning the 2nd to 85th empirical percentiles.
    """
    R = roi_means(raw_suvr, hemi).astype(np.float64)  # (N, 29)

    def _mode_1d(vals):
        if len(vals) < 2 or np.std(vals) < 1e-12:
            return float(np.median(vals))
        lo, hi = np.percentile(vals, [2, 85])
        if hi <= lo + 1e-12:
            return float(np.median(vals))
        kde = gaussian_kde(vals)
        grid = np.linspace(lo, hi, 256)
        return float(grid[np.argmax(kde(grid))])

    roi_mode = np.array([_mode_1d(R[:, j]) for j in range(R.shape[1])], dtype=np.float32)
    return {
        "hemi": hemi,
        "anchor_type": "kde_mode",
        "roi_mu0": roi_mode,
    }


def semi_uot_cost_and_coupling(
    src_raw,
    tgt_raw,
    src_anchor,
    tgt_anchor,
    hemi,
    tilt_lambda=32.0,
    tau=0.05,
    n_iter=200,
):
    """
    Compute the mode-centered regional biological dissimilarity matrix Phi_bio and
    solve the semi-unbalanced entropic optimal transport endpoint coupling:

        min_{P >= 0, P 1 = pi_0} <P, Phi_bio>
                                 + (1 / tilt_lambda) KL(P || pi_0 x pi_1)
                                 + tau KL(P^T 1 || pi_1)

    via log-domain generalized Sinkhorn scaling.

    Setting tilt_lambda <= 0 recovers the uniform product coupling pi_0 x pi_1 (DSBM).
    Setting tau <= 0 recovers pure source-anchored Gibbs tilting q_lambda(x_1 | x_0).
    """
    Rs = roi_means(src_raw, hemi).astype(np.float64) - src_anchor["roi_mu0"][None, :]
    Rt = roi_means(tgt_raw, hemi).astype(np.float64) - tgt_anchor["roi_mu0"][None, :]
    a2 = (Rs ** 2).sum(axis=1, keepdims=True)
    b2 = (Rt ** 2).sum(axis=1, keepdims=True).T
    C = np.maximum(a2 + b2 - 2.0 * (Rs @ Rt.T), 0.0) / Rs.shape[1]

    n_s, n_t = C.shape
    if tilt_lambda <= 0.0:
        P = np.full((n_s, n_t), 1.0 / (n_s * n_t), dtype=np.float64)
        W = np.full((n_s, n_t), 1.0 / n_t, dtype=np.float64)
        return C, P, W, Rs

    eps_ot = 1.0 / float(tilt_lambda)
    log_K = -C / eps_ot
    log_r = np.full(n_s, -np.log(n_s), dtype=np.float64)
    log_c = np.full(n_t, -np.log(n_t), dtype=np.float64)
    u = np.zeros(n_s, dtype=np.float64)
    v = np.zeros(n_t, dtype=np.float64)
    zeta = 0.0 if tau <= 0.0 else (1.0 if np.isinf(tau) else float(tau) / (float(tau) + eps_ot))

    for _ in range(n_iter):
        m1 = log_K + v[None, :]
        mx1 = m1.max(axis=1, keepdims=True)
        u = log_r - (mx1[:, 0] + np.log(np.exp(m1 - mx1).sum(axis=1)))
        if zeta == 0.0:
            v[:] = 0.0
        else:
            m2 = log_K + u[:, None]
            mx2 = m2.max(axis=0, keepdims=True)
            v = zeta * (log_c - (mx2[0, :] + np.log(np.exp(m2 - mx2).sum(axis=0))))

    P = np.exp(u[:, None] + log_K + v[None, :])
    W = P / P.sum(axis=1, keepdims=True)
    return C, P, W, Rs


def compute_tail_boost_probs(Rs_centered, alpha=2.0):
    """
    Compute unsupervised tail-boosted source sampling probabilities from
    mode-centered positive regional excursions:

        e(x_0) = (1 / K) sum_j max(r_j(x_0) - m_j^(0), 0)
        nu(x_0) proportional to 1 + alpha * (e(x_0) / SD(e))^2.
    """
    n_s = Rs_centered.shape[0]
    if alpha <= 0.0:
        return np.full(n_s, 1.0 / n_s, dtype=np.float64)
    exc = np.maximum(Rs_centered, 0.0).mean(axis=1)
    w = 1.0 + float(alpha) * (exc / max(float(np.std(exc)), 1e-4)) ** 2
    return w / w.sum()


def mehler_bridge_sample(x0, x1, t, eps, omega, projector):
    """
    Sample X_t from the exact Feynman-Kac harmonic (Mehler) bridge conditioned on (x0, x1)
    with running potential V(x; x0) = (omega^2 / (2 * eps)) ||H_perp(x - x0)||^2,
    and return exact forward and backward Doob h-transform target drifts.

    Args:
        x0, x1    : (B, 1, V) tensors in network space
        t         : (B,) tensor in (0, 1)
        eps       : float diffusion scale
        omega     : float >= 0 harmonic stiffness (0 -> standard Brownian bridge)
        projector : ROIProjector (required when omega > 0)

    Returns:
        xt, fwd_target, bwd_target : each (B, 1, V)
    """
    b = x0.shape[0]
    te = t.view(b, 1, 1)
    z = torch.randn_like(x0)

    if omega <= 1e-6 or projector is None:
        xt = (1.0 - te) * x0 + te * x1 + torch.sqrt(eps * te * (1.0 - te)) * z
        fwd_target = (x1 - xt) / (1.0 - te)
        bwd_target = (x0 - xt) / te
        return xt, fwd_target, bwd_target

    x0_par, x0_perp = projector.decompose(x0)
    x1_par, x1_perp = projector.decompose(x1)
    z_par, z_perp = projector.decompose(z)

    # Parallel subspace (regional tracer shift): standard Brownian bridge
    xt_par = (1.0 - te) * x0_par + te * x1_par + torch.sqrt(eps * te * (1.0 - te)) * z_par
    fwd_par = (x1_par - xt_par) / (1.0 - te)
    bwd_par = (x0_par - xt_par) / te

    # Orthogonal subspace (intra-ROI topography): exact Mehler harmonic bridge
    w = float(omega)
    sinh_w = torch.sinh(torch.tensor(w, device=x0.device, dtype=x0.dtype))
    sinh_wt = torch.sinh(w * te)
    sinh_w1t = torch.sinh(w * (1.0 - te))
    cosh_w1t = torch.cosh(w * (1.0 - te))
    cosh_wt = torch.cosh(w * te)

    y1 = x1_perp - x0_perp
    mu_y = (sinh_wt / sinh_w) * y1
    std_y = torch.sqrt((eps / w) * (sinh_wt * sinh_w1t / sinh_w).clamp_min(0.0))
    yt = mu_y + std_y * z_perp
    xt_perp = x0_perp + yt

    fwd_perp = (w / sinh_w1t) * (y1 - yt * cosh_w1t)
    bwd_perp = -(w * cosh_wt / sinh_wt) * yt

    return xt_par + xt_perp, fwd_par + fwd_perp, bwd_par + bwd_perp
