"""Simulator collection with noisy execution, clean action history and exact RSI."""

import torch
from .core import ACTION_DIM, OBS_DIM, observation, flatten_history, reward, terminated
from .data import ReturnSampler
from .env import Environment


class Runner:
    def __init__(self, cfg, lib, scene, replay=None, evaluation=False):
        self.cfg, self.lib, self.replay = cfg, lib, replay
        self.env = Environment(cfg, scene, evaluation=evaluation)
        self.sampler = ReturnSampler(lib, cfg.gamma)
        n, device = cfg.num_envs, lib.device
        self.ids = torch.arange(n, device=device)
        self.frame = torch.zeros(n, device=device, dtype=torch.long)
        self.prev = torch.zeros(n, ACTION_DIM, device=device)
        self.hist = torch.zeros(cfg.history, n, OBS_DIM, device=device)
        self.ep_len = torch.zeros(n, device=device, dtype=torch.long)
        self.ep_frames = torch.zeros(n, cfg.episode_steps, device=device, dtype=torch.long)
        self.ep_rewards = torch.zeros(n, cfg.episode_steps, device=device)
        self.is_start = torch.ones(n, device=device, dtype=torch.bool)
        if not evaluation:
            self.reset(self.ids)

    @torch.no_grad()
    def reset(self, ids, frames=None):
        f = self.sampler.sample(len(ids)) if frames is None else frames
        self.frame[ids] = f
        self.env.reset(self.lib.states[f], ids)
        self.prev[ids] = 0
        self.ep_len[ids] = 0
        self.is_start[ids] = True
        obs = observation(
            self.env.state()[ids], self.prev[ids], self.env.xi[ids], noise=not self.env.evaluation
        )
        self.hist[:, ids] = obs[None]

    @torch.no_grad()
    def collect(self, actor):
        state, frame, xi = self.env.state(), self.frame.clone(), self.env.xi.clone()
        clean = actor(flatten_history(self.hist), self.lib.window(frame, self.cfg.future_frames))
        executed = clean + self.cfg.action_noise * torch.randn_like(clean)
        sn = self.env.step(executed)
        terms = reward(
            sn, clean, self.prev, self.lib.states[frame], self.lib.fk, self.lib.ref_bodies(frame)
        )
        r = sum(terms.values())
        term = terminated(sn, self.lib.states[frame])
        clip_end = frame >= self.lib.last[frame]
        tout = clip_end | (self.ep_len + 1 >= self.cfg.episode_steps)
        done = term | tout
        zeros = torch.zeros_like(r)
        self.replay.add(
            self.ids,
            state,
            clean,
            executed,
            xi,
            r,
            zeros,
            frame,
            self.lib.clip[frame],
            torch.zeros_like(done),
            self.is_start,
        )
        self.ep_frames[self.ids, self.ep_len] = frame
        self.ep_rewards[self.ids, self.ep_len] = r
        self.ep_len += 1
        self.prev.copy_(clean)
        self.is_start[:] = False
        self.frame = torch.minimum(frame + 1, self.lib.last[frame])
        obs = observation(sn, clean, xi, noise=True)
        self.hist = torch.cat((self.hist[1:], obs[None]), 0)
        ids = done.nonzero().flatten()
        metrics = dict(
            real_reward=float(r.mean()), finished_episodes=len(ids), terminated=int(term.sum())
        )
        if len(ids):
            self.replay.add(
                ids,
                sn[ids],
                clean[ids] * 0,
                executed[ids] * 0,
                xi[ids],
                zeros[ids],
                term[ids].float(),
                self.frame[ids],
                self.lib.clip[frame[ids]],
                torch.ones_like(done[ids]),
                torch.zeros_like(done[ids]),
            )
            mask = (
                torch.arange(self.cfg.episode_steps, device=ids.device)[None]
                < self.ep_len[ids, None]
            )
            returns = (self.ep_rewards[ids] * mask).sum(1)
            metrics["episode_normalized_return"] = float(
                (returns / (0.1 * self.ep_len[ids])).mean()
            )
            self.sampler.update(
                self.ep_frames[ids],
                self.ep_rewards[ids],
                self.ep_len[ids],
                term[ids],
                clip_end[ids],
            )
            self.replay.end_episode(ids)
            self.reset(ids)
        return metrics
