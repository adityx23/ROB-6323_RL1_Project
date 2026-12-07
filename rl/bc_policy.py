"""Batched in-process ACT / Diffusion Policy (a diverse/bc_train.py run) for RL: the counterpart of pi05_rl.Pi05RL.

    pol = BCPolicy(RUN_DIR)                 # runs/diverse/bc/<act|diffusion|...>
    b = pol.prep(obs_list)                  # color_env observations -> raw tensors
    f = pol.features(b)                     # (N, F) frozen features for critics / residual actors
    c = pol.sample(b, n)                    # (N, n, T, 7) candidate chunks, raw action units (arm deltas, gripper)
    q = pol.to_robot(c[:, 0], state)        # (N, T, 7) absolute joint targets for ColoredStackEnv.step
    pol.norm_rows(x) / pol.denorm_rows(y)   # raw <-> the policy's own action normalization (critic inputs)
    loss = pol.sl_loss(b, target)           # the policy's own BC loss on target chunks (PA-RL distillation)

Candidates: DP samples its denoising noise (stochastic as trained). ACT is deterministic at test time (CVAE latent
z = 0); its candidates use z ~ N(0, I) through a pre-hook on the latent projection (sample 0 keeps z = 0) plus
optional Gaussian noise of std `act_noise` in normalized action units, since ACT's decoder may ignore z (KL weight 10).
Features: ACT = global-average-pooled ResNet18 maps of both cameras (2 x 512); DP = its global conditioning vector
(state + spatial-softmax keypoints + prompt RGB). The prompt RGB (6) and state (19) are always appended.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import pathlib
import sys

import numpy as np
import torch

PROJ = os.environ.get("PROJ", str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.path.join(PROJ, "diverse"))
from bc_train import IMAGES, PROMPT_RE, color_table, prompt_vec  # noqa: E402

CLIENT = {"observation.images.front": "observation/front", "observation.images.wrist": "observation/wrist"}


class BCPolicy:
    def __new__(cls, run_dir, *args, **kw):
        if (pathlib.Path(run_dir) / "state_policy.json").exists():  # state-based flow policy (rl/state_policy.py)
            from state_policy import StatePolicy
            return StatePolicy(run_dir, *args, **kw)
        return super().__new__(cls)

    def __init__(self, run_dir, act_noise: float = 0.0, device: str = "cuda"):
        run = pathlib.Path(run_dir)
        self.run, self.dev = run, device
        self.meta = json.load(open(run / "meta.json"))
        self.kind = self.meta["policy"]
        if self.kind == "act":
            from lerobot.common.policies.act.modeling_act import ACTPolicy as P
        else:
            from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy as P
        self.policy = P.from_pretrained(run / "policy").to(device).eval()
        cfg = self.policy.config
        self.T = cfg.chunk_size if self.kind == "act" else cfg.horizon
        self.table = color_table()
        self.act_noise = act_noise
        buf = dict(self.policy.unnormalize_outputs.named_parameters())
        if "buffer_action.mean" in buf:
            self.center, self.scale = buf["buffer_action.mean"].detach(), buf["buffer_action.std"].detach()
        else:  # min-max: [-1, 1] <-> [min, max]
            lo, hi = buf["buffer_action.min"].detach(), buf["buffer_action.max"].detach()
            self.center, self.scale = (hi + lo) / 2, ((hi - lo) / 2).clamp_min(1e-6)
        self._z = None
        self._feat_maps = []
        self.fmodel = self.policy  # model the critic features come from (freeze_features: a frozen copy)
        self._hook(self.policy)
        self.outcome_cond = self.policy.config.input_features["observation.environment_state"].shape[0] == 7
        self.flag = 0.0  # outcome flag appended to the prompt vector when outcome_cond (+1 success, -1 failure, 0 none)

    def enable_outcome_cond(self):
        """Outcome-conditioned policy (CFGRL): append a flag to observation.environment_state (6 -> 7) and give it a
        zero-initialized input column in every layer that reads that vector, so flag = 0 reproduces the base."""
        if self.outcome_cond:
            return
        assert not any("environment_state" in n for n, _ in self.policy.normalize_inputs.named_parameters()), \
            "environment_state must be unnormalized"

        def widen(lin):
            new = torch.nn.Linear(lin.in_features + 1, lin.out_features, bias=lin.bias is not None).to(lin.weight)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :-1] = lin.weight
                if lin.bias is not None:
                    new.bias.copy_(lin.bias)
            return new

        if self.kind == "act":
            m = self.policy.model
            m.encoder_env_state_input_proj = widen(m.encoder_env_state_input_proj)
        else:  # the env vector is the last block of the global conditioning, which is the last block of each FiLM input
            for blk in self.policy.diffusion.unet.modules():
                if hasattr(blk, "cond_encoder"):
                    blk.cond_encoder[1] = widen(blk.cond_encoder[1])
        feats = self.policy.config.input_features
        feats["observation.environment_state"] = dataclasses.replace(feats["observation.environment_state"], shape=(7,))
        self.outcome_cond = True

    def _hook(self, pmod):
        if self.kind == "act":
            m = pmod.model
            m.encoder_latent_input_proj.register_forward_pre_hook(
                lambda mod, args: (self._z,) if self._z is not None else None)
            m.backbone.register_forward_hook(lambda mod, inp, out: self._feat_maps.append(out["feature_map"]))

    def freeze_features(self):
        """Keep the critic features fixed while the policy weights are fine-tuned (PA-RL)."""
        self.fmodel = copy.deepcopy(self.policy).eval()
        for p in self.fmodel.parameters():
            p.requires_grad_(False)
        self._hook(self.fmodel)

    # ------------------------------------------------------------------ inputs
    def prep(self, obs_list, flags=None) -> dict:
        d = self.dev
        b = {dst: torch.from_numpy(np.stack([o[src] for o in obs_list])).to(d).permute(0, 3, 1, 2).float() / 255.0
             for dst, src in CLIENT.items()}
        b["observation.state"] = torch.from_numpy(np.stack([o["observation/state"] for o in obs_list])).to(d).float()
        env = np.stack([prompt_vec(str(o["prompt"]), self.table) for o in obs_list])
        if self.outcome_cond:
            f = np.broadcast_to(np.asarray(self.flag if flags is None else flags, np.float32), (len(env),))
            env = np.concatenate([env, f[:, None]], 1).astype(np.float32)
        b["observation.environment_state"] = torch.from_numpy(env).to(d)
        return b

    def with_flag(self, b: dict, flag: float) -> dict:
        b = dict(b)
        e = b["observation.environment_state"].clone()
        e[:, -1] = flag
        b["observation.environment_state"] = e
        return b

    @torch.no_grad()
    def sample_guided(self, b: dict, w: float) -> torch.Tensor:
        """(N, T, 7) raw chunk with outcome guidance: unconditional (flag 0) + w * (success (flag +1) - unconditional).
        DP: classifier-free guidance on the predicted noise at every DDIM step; ACT (deterministic regressor):
        the same extrapolation on the output chunk. w = 0 is the base; w = 1 is the success-conditioned policy."""
        b0, b1 = self.with_flag(b, 0.0), self.with_flag(b, 1.0)
        if self.kind == "act":
            x0, x1 = self.sample(b0, 1)[:, 0], self.sample(b1, 1)[:, 0]
            return x0 + w * (x1 - x0)
        d = self.policy.diffusion
        gc0, gc1 = (d._prepare_global_conditioning(self._norm_in(bb)) for bb in (b0, b1))
        N = len(gc0)
        x = torch.randn(N, self.T, self.policy.config.action_feature.shape[0], device=gc0.device)
        d.noise_scheduler.set_timesteps(d.num_inference_steps)
        for t in d.noise_scheduler.timesteps:
            tt = torch.full((N,), t, dtype=torch.long, device=x.device)
            e0, e1 = d.unet(x, tt, global_cond=gc0), d.unet(x, tt, global_cond=gc1)
            x = d.noise_scheduler.step(e0 + w * (e1 - e0), t, x).prev_sample
        return self.policy.unnormalize_outputs({"action": x.float()})["action"]

    def _norm_in(self, b: dict) -> dict:
        p = self.policy
        if self.kind == "act":
            nb = p.normalize_inputs(dict(b))
            nb["observation.images"] = [nb[k] for k in p.config.image_features]
        else:
            nb = p.normalize_inputs({k: v[:, None] for k, v in b.items()})
            nb["observation.images"] = torch.stack([nb[k] for k in p.config.image_features], dim=-4)
        return nb

    @torch.no_grad()
    def features(self, b: dict) -> torch.Tensor:
        nb = self._norm_in(b)
        if self.kind == "act":
            self._feat_maps.clear()
            self._z = torch.zeros(len(b["observation.state"]), self.policy.config.latent_dim, device=self.dev)
            self.fmodel.model(nb)
            self._z = None
            f = torch.cat([fm.mean(dim=(2, 3)) for fm in self._feat_maps[-len(IMAGES):]], -1)
        else:
            f = self.fmodel.diffusion._prepare_global_conditioning(nb)
        return torch.cat([f.float(), b["observation.state"], b["observation.environment_state"]], -1)

    # ------------------------------------------------------------------ actions
    @torch.no_grad()
    def sample(self, b: dict, n: int = 1, generator=None) -> torch.Tensor:
        """(N, n, T, 7) raw-unit candidate chunks; for ACT sample 0 is the deterministic policy output."""
        N = len(b["observation.state"])
        rep = {k: v.repeat_interleave(n, 0) for k, v in b.items()}
        nb = self._norm_in(rep)
        if self.kind == "act":
            L = self.policy.config.latent_dim
            z = torch.randn(N, n, L, device=self.dev, generator=generator)
            z[:, 0] = 0.0
            self._z = z.reshape(N * n, L)
            x = self.policy.model(nb)[0]
            self._z = None
            self._feat_maps.clear()
            if self.act_noise > 0:
                eps = self.act_noise * torch.randn(x.shape, device=self.dev, generator=generator)
                eps.view(N, n, *x.shape[1:])[:, 0] = 0.0
                x = x + eps
        else:
            gc = self.policy.diffusion._prepare_global_conditioning(nb)
            x = self.policy.diffusion.conditional_sample(N * n, global_cond=gc, generator=generator)
        x = self.policy.unnormalize_outputs({"action": x.float()})["action"]
        return x.reshape(N, n, self.T, -1)

    # ------------------------------------------------------------------ DSRL: actions from a given input noise
    def noise_dim(self) -> int:
        """DSRL action size: ACT's CVAE latent z, or DP's initial denoising noise (T x 7)."""
        return self.policy.config.latent_dim if self.kind == "act" else self.T * self.policy.config.action_feature.shape[0]

    def sample_from_noise(self, b: dict, w: torch.Tensor) -> torch.Tensor:
        """(N, T, 7) raw chunk from noise w (N, noise_dim): ACT decodes with z = w; DP runs its deterministic DDIM
        chain from x_T = w. w ~ N(0, I) reproduces the base policy (for ACT, w = 0 is its test-time output)."""
        with torch.no_grad():
            nb = self._norm_in(b)
            N = len(w)
            if self.kind == "act":
                self._z = w.float()
                x = self.policy.model(nb)[0]
                self._z = None
                self._feat_maps.clear()
            else:
                d = self.policy.diffusion
                gc = d._prepare_global_conditioning(nb)
                x = w.float().reshape(N, self.T, -1)
                d.noise_scheduler.set_timesteps(d.num_inference_steps)
                for t in d.noise_scheduler.timesteps:
                    out = d.unet(x, torch.full((N,), t, dtype=torch.long, device=x.device), global_cond=gc)
                    x = d.noise_scheduler.step(out, t, x).prev_sample
            return self.policy.unnormalize_outputs({"action": x.float()})["action"]

    # ------------------------------------------------------------------ DPPO: the DP denoising chain as a policy
    def global_cond(self, b: dict) -> torch.Tensor:
        with torch.no_grad():
            return self.policy.diffusion._prepare_global_conditioning(self._norm_in(b))

    def _ddim_mean(self, x, k, gc):
        """Mean of x_{k+1} given x_k at denoising step k (eta = 0 DDIM update, x0 clipped as in training)."""
        d = self.policy.diffusion
        sch, ts = d.noise_scheduler, self._ts
        t = int(ts[k])
        prev = t - sch.config.num_train_timesteps // d.num_inference_steps
        a_t = sch.alphas_cumprod[t].to(x.device)
        a_p = (sch.alphas_cumprod[prev] if prev >= 0 else sch.final_alpha_cumprod).to(x.device)
        eps = d.unet(x, torch.full((len(x),), t, dtype=torch.long, device=x.device), global_cond=gc)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        if sch.config.clip_sample:
            r = sch.config.clip_sample_range
            x0 = x0.clamp(-r, r)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
        return a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps

    def _setup_chain(self):
        d = self.policy.diffusion
        assert d.config.prediction_type == "epsilon", d.config.prediction_type
        d.noise_scheduler.set_timesteps(d.num_inference_steps)
        self._ts = d.noise_scheduler.timesteps.clone()

    @torch.no_grad()
    def dp_chain(self, gc, sigma: float):
        """Stochastic DDIM chain (DPPO): x_{k+1} ~ N(mean_k, sigma^2). Returns raw chunk (N, T, 7), the chain
        (N, K+1, T, 7) normalized, and per-step log-probs (N, K)."""
        self._setup_chain()
        N = len(gc)
        x = torch.randn(N, self.T, self.policy.config.action_feature.shape[0], device=gc.device)
        chain, logp = [x], []
        for k in range(len(self._ts)):
            m = self._ddim_mean(x, k, gc)
            x = m + sigma * torch.randn_like(m)
            logp.append(torch.distributions.Normal(m, sigma).log_prob(x).sum((1, 2)))
            chain.append(x)
        x0 = x.clamp(-1.5, 1.5)
        return self.policy.unnormalize_outputs({"action": x0})["action"], torch.stack(chain, 1), torch.stack(logp, 1)

    def dp_chain_logp(self, gc, chain, sigma: float):
        """(N, K) per-denoising-step log-probs of stored chains under the current weights (differentiable)."""
        self._setup_chain()
        out = []
        for k in range(len(self._ts)):
            m = self._ddim_mean(chain[:, k], k, gc)
            out.append(torch.distributions.Normal(m, sigma).log_prob(chain[:, k + 1]).sum((1, 2)))
        return torch.stack(out, 1)

    def to_robot(self, chunk_raw, state) -> np.ndarray:
        a = np.array(chunk_raw.detach().cpu() if torch.is_tensor(chunk_raw) else chunk_raw, np.float32, copy=True)
        s = state.detach().cpu().numpy() if torch.is_tensor(state) else np.asarray(state)
        a[..., :6] += s[:, None, :6]
        return a

    def norm_rows(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.center) / self.scale

    def denorm_rows(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.scale + self.center

    # ------------------------------------------------------------------ training (PA-RL distillation)
    def sl_loss(self, b: dict, target_raw: torch.Tensor) -> torch.Tensor:
        """The policy's own BC loss on (observation, target chunk) pairs; target_raw (N, T, 7) in raw units."""
        p = self.policy
        pad = torch.zeros(target_raw.shape[:2], dtype=torch.bool, device=self.dev)
        if self.kind == "act":
            batch = dict(b, action=target_raw, action_is_pad=pad)
        else:
            batch = {k: v[:, None] for k, v in b.items()}
            batch.update(action=target_raw, action_is_pad=pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = p.forward(batch)
        return loss

    def save(self, out_dir):
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.policy.save_pretrained(out / "policy")
        json.dump(self.meta, open(out / "meta.json", "w"), indent=1)
