import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from fk_utils import ROIProjector, mehler_bridge_sample
from layer import GaussianSmoothingLayer


class EMA:
    """Exponential moving average shadow weights."""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict):
        self.shadow.load_state_dict(state_dict)


class FKRSBMModel:
    """
    Feynman-Kac Reweighted Schrodinger Bridge Matching (FKRSBM) model.

    Training:
      Single-stage Markovian projection regressing forward and backward cortical
      drift networks onto exact closed-form Mehler harmonic bridge targets between
      semi-unbalanced entropic OT endpoint pairs, with EMA parameter averaging.

    Inference:
      Euler-Maruyama SDE (default) or probability-flow ODE integration using EMA
      weights, followed by 1-ring spherical Gaussian smoothing in network space.
    """

    def __init__(
        self,
        fwd_net,
        bwd_net,
        eps=0.005,
        omega=2.0,
        hemi="lh",
        device="cpu",
        ema_decay=0.999,
        smoothing_sigma=0.05,
        start_level=6,
    ):
        self.device = torch.device(device)
        self.fwd = fwd_net.to(self.device)
        self.bwd = bwd_net.to(self.device)
        self.eps = float(eps)
        self.omega = float(omega)
        self.hemi = hemi

        self.fwd_ema = EMA(self.fwd, ema_decay) if ema_decay > 0 else None
        self.bwd_ema = EMA(self.bwd, ema_decay) if ema_decay > 0 else None
        self.smoother = (
            GaussianSmoothingLayer(start_level, sigma=smoothing_sigma).to(self.device)
            if smoothing_sigma > 0
            else None
        )
        self.projector = (
            ROIProjector(hemi).to(self.device)
            if (self.omega > 1e-6 and hemi is not None)
            else None
        )

    def sample_bridge(self, x0, x1):
        b = x0.shape[0]
        t = torch.rand(b, device=x0.device) * (1.0 - 2e-4) + 1e-4
        xt, fwd_target, bwd_target = mehler_bridge_sample(
            x0, x1, t, self.eps, self.omega, self.projector
        )
        return xt, t, fwd_target, bwd_target

    @staticmethod
    def _weighted_mse(pred, target, weight=None):
        if weight is None:
            return F.mse_loss(pred, target)
        per_sample = ((pred - target) ** 2).flatten(1).mean(dim=1)
        return (weight * per_sample).sum() / weight.sum()

    def train_step(self, x0, x1, optimizer, weight=None):
        """One bridge-matching update (forward and backward backpropagated sequentially)."""
        xt, t, fwd_target, bwd_target = self.sample_bridge(x0, x1)
        optimizer.zero_grad(set_to_none=True)

        loss_fwd = self._weighted_mse(self.fwd(xt, t), fwd_target, weight)
        loss_fwd.backward()

        loss_bwd = self._weighted_mse(self.bwd(xt, t), bwd_target, weight)
        loss_bwd.backward()

        optimizer.step()
        if self.fwd_ema is not None:
            self.fwd_ema.update(self.fwd)
            self.bwd_ema.update(self.bwd)

        return 0.5 * (loss_fwd.item() + loss_bwd.item())

    def train(
        self,
        sampler,
        optimizer,
        max_iters=20000,
        save_every=2000,
        log_every=100,
        checkpoint_dir="checkpoints",
        start_iter=1,
        use_importance_weight=True,
        config=None,
    ):
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.fwd.train()
        self.bwd.train()

        t0 = time.time()
        running_loss = 0.0
        n_logged = 0

        for step in range(start_iter, max_iters + 1):
            x0, x1, w = sampler.sample()
            x0 = x0.to(self.device)
            x1 = x1.to(self.device)
            weight = w.to(self.device) if use_importance_weight else None

            running_loss += self.train_step(x0, x1, optimizer, weight=weight)
            n_logged += 1

            if step % log_every == 0 or step == max_iters:
                elapsed = max(time.time() - t0, 1e-6)
                done = step - start_iter + 1
                it_per_s = done / elapsed
                eta_min = (max_iters - step) / max(it_per_s, 1e-6) / 60.0
                print(
                    f"[iter {step}/{max_iters}] loss={running_loss / max(n_logged, 1):.5f} "
                    f"({it_per_s:.2f} it/s, ETA {eta_min:.1f} min)",
                    flush=True,
                )
                running_loss = 0.0
                n_logged = 0

            if save_every > 0 and step % save_every == 0:
                ckpt_path = os.path.join(checkpoint_dir, f"fkrsbm_iter_{step}.pt")
                self.save_checkpoint(
                    ckpt_path,
                    step=step,
                    optimizer=optimizer,
                    config=config,
                    src_anchor=sampler.src_anchor,
                    tgt_anchor=sampler.tgt_anchor,
                )
                print(f"Saved checkpoint: {ckpt_path}", flush=True)

    def smooth(self, x):
        return self.smoother(x) if self.smoother is not None else x

    @torch.no_grad()
    def integrate(self, x, direction="forward", n_steps=100, use_ema=True, stochastic=True, use_bf16=False):
        """Integrate forward (t=0 -> 1) or backward (t=1 -> 0) via Euler-Maruyama SDE or PF-ODE."""
        if not stochastic:
            return self.integrate_pf_ode(x, direction=direction, n_steps=n_steps, use_ema=use_ema, use_bf16=use_bf16)

        if direction == "forward":
            net = self.fwd_ema.shadow if (use_ema and self.fwd_ema is not None) else self.fwd
            times = np.linspace(0.0, 1.0, n_steps + 1)
        elif direction == "backward":
            net = self.bwd_ema.shadow if (use_ema and self.bwd_ema is not None) else self.bwd
            times = np.linspace(1.0, 0.0, n_steps + 1)
        else:
            raise ValueError(f"Unknown direction: {direction}")

        was_training = net.training
        net.eval()
        b = x.shape[0]
        amp_enabled = bool(use_bf16 and self.device.type == "cuda")

        for i in range(n_steps):
            dt = float(abs(times[i + 1] - times[i]))
            t = torch.full((b,), float(times[i]), device=x.device)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v = net(x, t).float()
            else:
                v = net(x, t)
            x = x + v * dt + np.sqrt(self.eps * dt) * torch.randn_like(x)

        if was_training:
            net.train()
        return x

    @torch.no_grad()
    def integrate_pf_ode(self, x, direction="forward", n_steps=100, use_ema=True, use_bf16=False):
        """Probability-flow ODE integration: dx/dt = +/- 0.5 * (v_fwd - v_bwd)."""
        fwd = self.fwd_ema.shadow if (use_ema and self.fwd_ema is not None) else self.fwd
        bwd = self.bwd_ema.shadow if (use_ema and self.bwd_ema is not None) else self.bwd
        modes = (fwd.training, bwd.training)
        fwd.eval()
        bwd.eval()

        if direction == "forward":
            times = np.linspace(0.0, 1.0, n_steps + 1)
            sign = 1.0
        elif direction == "backward":
            times = np.linspace(1.0, 0.0, n_steps + 1)
            sign = -1.0
        else:
            raise ValueError(f"Unknown direction: {direction}")

        b = x.shape[0]
        amp_enabled = bool(use_bf16 and self.device.type == "cuda")
        for i in range(n_steps):
            dt = float(abs(times[i + 1] - times[i]))
            t = torch.full((b,), float(times[i]), device=x.device)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vf = fwd(x, t).float()
                    vb = bwd(x, t).float()
            else:
                vf = fwd(x, t)
                vb = bwd(x, t)
            x = x + sign * 0.5 * (vf - vb) * dt

        fwd.train(modes[0])
        bwd.train(modes[1])
        return x

    @torch.no_grad()
    def translate(self, data, direction="forward", n_steps=100, batch_size=16, use_ema=True, stochastic=True, use_bf16=False):
        """Translate (N, 1, V) numpy array in network space -> smoothed (N, 1, V) numpy array in network space."""
        outputs = []
        for i in range(0, len(data), batch_size):
            x = torch.from_numpy(np.asarray(data[i : i + batch_size], dtype=np.float32)).to(self.device)
            y = self.integrate(
                x,
                direction=direction,
                n_steps=n_steps,
                use_ema=use_ema,
                stochastic=stochastic,
                use_bf16=use_bf16,
            )
            outputs.append(self.smooth(y).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def save_checkpoint(self, path, step=0, optimizer=None, config=None, src_anchor=None, tgt_anchor=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "step": int(step),
            "fwd": self.fwd.state_dict(),
            "bwd": self.bwd.state_dict(),
            "eps": self.eps,
            "omega": self.omega,
            "hemi": self.hemi,
        }
        if self.fwd_ema is not None:
            payload["fwd_ema"] = self.fwd_ema.state_dict()
            payload["bwd_ema"] = self.bwd_ema.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if config is not None:
            payload["config"] = config
        if src_anchor is not None:
            payload["src_anchor"] = src_anchor
        if tgt_anchor is not None:
            payload["tgt_anchor"] = tgt_anchor

        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load_checkpoint(self, path, optimizer=None):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.fwd.load_state_dict(ckpt["fwd"])
        self.bwd.load_state_dict(ckpt["bwd"])
        if self.fwd_ema is not None and "fwd_ema" in ckpt:
            self.fwd_ema.load_state_dict(ckpt["fwd_ema"])
            self.bwd_ema.load_state_dict(ckpt["bwd_ema"])
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        return ckpt
