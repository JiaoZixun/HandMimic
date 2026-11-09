"""Paper Eq.1–3; no target critic, hand-coded dynamics, or real-trajectory actor fit."""

from contextlib import contextmanager
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .core import observation, flatten_history, reward, state_error


@contextmanager
def frozen(*modules):
    flags = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    try:
        for p, _ in flags:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


def gae_targets(rewards, dhat_next, values, gamma=0.99, lam=0.95):
    with torch.no_grad():
        out = torch.empty_like(rewards)
        R = values[-1].clone()
        for t in range(len(rewards) - 1, -1, -1):
            R = rewards[t] + gamma * (1 - dhat_next[t]) * ((1 - lam) * values[t + 1] + lam * R)
            out[t] = R
        return out


def objective(rewards, survival, terminal_value, gamma):
    H = len(rewards)
    disc = gamma ** torch.arange(H, device=rewards.device, dtype=rewards.dtype)
    return (
        (disc[:, None] * survival[:-1] * rewards).sum(0) + gamma**H * survival[-1] * terminal_value
    ).mean()


def wm_loss(wm, windows, lib):
    s = windows.states[0]
    state_losses, term_losses = [], []
    for t in range(len(windows.a_exec)):
        s = wm(s, windows.a_exec[t], windows.xi)
        state_losses.append(state_error(s, windows.states[t + 1]).square().sum(-1).mean())
        logits = wm.termination_logits(s, lib.states[windows.frame[t]])
        term_losses.append(F.binary_cross_entropy_with_logits(logits, windows.done[t]))
    state_loss, term_loss = torch.stack(state_losses).mean(), torch.stack(term_losses).mean()
    return state_loss + term_loss, dict(state_loss=state_loss.detach(), term_bce=term_loss.detach())


def imagine(wm, actor, critic, lib, start, cfg):
    s, frame, prev = start.state, start.frame, start.prev_action
    hist = observation(
        start.hist_states,
        start.hist_actions,
        start.xi[None].expand(len(start.hist_states), -1, -1),
        noise=True,
    )
    states, goals = [s], [lib.window(frame, cfg.future_frames)]
    rs, ds, survival = [], [], [torch.ones(len(s), device=s.device)]

    def step(s, a, prev, xi, ref, *rb):
        sn = wm(s, a, xi)
        terms = reward(sn, a, prev, ref, lib.fk, rb)
        r = sum(terms.values())
        d = torch.sigmoid(wm.termination_logits(sn, ref))
        obs = observation(sn, a, xi, noise=True)
        return sn, r, d, obs

    for _ in range(cfg.horizon):
        obsflat = flatten_history(hist)
        if cfg.checkpoint_imagination:
            a = checkpoint(actor, obsflat, goals[-1], use_reentrant=False)
        else:
            a = actor(obsflat, goals[-1])
        args = (s, a, prev, start.xi, lib.states[frame], *lib.ref_bodies(frame))
        if cfg.checkpoint_imagination:
            sn, r, d, obs = checkpoint(step, *args, use_reentrant=False)
        else:
            sn, r, d, obs = step(*args)
        hist = torch.cat((hist[1:], obs[None]), 0)
        s, prev = sn, a
        frame = torch.minimum(frame + 1, lib.last[frame])
        states.append(s)
        goals.append(lib.window(frame, cfg.future_frames))
        rs.append(r)
        ds.append(d)
        survival.append(survival[-1] * (1 - d))
    return dict(
        states=torch.stack(states),
        goals=torch.stack(goals),
        rewards=torch.stack(rs),
        dhat=torch.stack(ds),
        survival=torch.stack(survival),
    )


class Learner:
    def __init__(self, cfg, wm, actor, critic, lib):
        self.cfg, self.wm, self.actor, self.critic, self.lib = cfg, wm, actor, critic, lib
        self.wm_opt = torch.optim.Adam(wm.parameters(), lr=cfg.lr)
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.lr)

    def set_lr(self, lr):
        for opt in (self.wm_opt, self.actor_opt, self.critic_opt):
            for g in opt.param_groups:
                g["lr"] = lr

    def fit_wm(self, replay):
        cfg = self.cfg
        totals = {}
        for _ in range(cfg.wm_batches):
            loss, metrics = wm_loss(
                self.wm, replay.sample_windows(cfg.wm_batch_size, cfg.wm_window), self.lib
            )
            self.wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.wm.parameters(), 1.0, error_if_nonfinite=True
            )
            self.wm_opt.step()
            metrics.update(loss=loss.detach(), grad_norm=norm.detach())
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0) + v
        return {"wm/" + k: float(v / cfg.wm_batches) for k, v in totals.items()}

    def improve_policy(self, replay):
        cfg = self.cfg
        start = replay.sample_starts(cfg.actor_batch_size, cfg.history)
        with frozen(self.wm, self.critic):
            ro = imagine(self.wm, self.actor, self.critic, self.lib, start, cfg)
            vh = self.critic(ro["states"][-1], ro["goals"][-1], start.xi)
            J = objective(ro["rewards"], ro["survival"], vh, cfg.gamma)
            self.actor_opt.zero_grad(set_to_none=True)
            (-J / cfg.horizon).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), 1.0, error_if_nonfinite=True
            )
            torch.nn.utils.clip_grad_value_(self.actor.parameters(), 0.1)
            self.actor_opt.step()
        metrics = dict(
            actor_objective=float(J.detach()),
            actor_grad_norm=float(norm),
            imag_reward=float(ro["rewards"].detach().mean()),
            imag_survival_H=float(ro["survival"][-1].detach().mean()),
        )
        with torch.no_grad():
            states, goals = ro["states"].detach(), ro["goals"].detach()
            H1, n = states.shape[:2]
            xis = start.xi[None].expand(H1, n, -1)
            values = self.critic(states, goals, xis)
            targets = gae_targets(
                ro["rewards"].detach(), ro["dhat"].detach(), values, cfg.gamma, cfg.gae_lambda
            ).flatten()
            ss, gg, xx = (x[:-1].flatten(0, 1) for x in (states, goals, xis))
        # Release BPTT graph before the 20 critic optimizer steps.
        del ro, vh, J
        for _ in range(cfg.critic_epochs):
            chunks = torch.randperm(len(targets), device=ss.device).tensor_split(
                cfg.critic_minibatches
            )
            for idx in chunks:
                pred = self.critic(ss[idx], gg[idx], xx[idx])
                loss = F.mse_loss(pred, targets[idx])
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 1.0, error_if_nonfinite=True
                )
                self.critic_opt.step()
        metrics.update(critic_loss=float(loss.detach()), critic_target_mean=float(targets.mean()))
        return metrics
