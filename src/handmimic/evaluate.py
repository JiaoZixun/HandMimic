"""Deterministic full-clip scoring in physics; failed tails count as zero reward."""

from pathlib import Path
import numpy as np
import torch
from .data.library import MotionLibrary, future_goals
from .models import Actor, state as st
from .rewards import Rewards, failure
from .trainer import Runner, policy_action


@torch.no_grad()
def evaluate(cfg, actor=None, checkpoint=None, split="test", limit=None, output=None):
    if actor is None:
        d = torch.load(checkpoint, map_location=cfg.device, weights_only=False)
        actor = Actor(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device)
        actor.load_state_dict(d["actor"])
    lib = MotionLibrary(cfg.paths.cache, split, cfg.object_id, cfg.device)
    actor.eval()
    reward = Rewards()
    reports = []
    for oid in sorted(lib.object_ids):
        runner = Runner(cfg, lib, oid, 1)
        try:
            for i, c in enumerate(lib.clips):
                if c["object_id"] != oid or (limit is not None and len(reports) >= limit):
                    continue
                ids = torch.tensor([i], device=cfg.device)
                runner.reset(torch.tensor([0], device=cfg.device), start_frame=0, clip_ids=ids)
                initial_state = runner.env.state()[0].cpu().numpy().copy()
                n = len(c["states"]) - 1
                pos = []
                angles = []
                scores = []
                contact_count = 0
                failed = False
                trace = []
                for t in range(n):
                    s = runner.env.state()
                    ref = lib.at(ids, torch.tensor([t + 1], device=cfg.device))
                    goals = future_goals(
                        lib, s, ids, torch.tensor([t + 1], device=cfg.device), cfg.future_frames
                    )
                    a = policy_action(
                        actor, s, runner.history, goals, runner.geometry, ref, cfg.residual_scale
                    )
                    nxt, info = runner.env.step(a)
                    rr, terms = reward(
                        nxt,
                        a,
                        ref,
                        1.0,
                        cfg.ablation,
                        contact_support=info["contacts"],
                        previous_action=s[:, st.PA],
                    )
                    contact = info["contacts"]
                    contact_count += int((contact[:, 0] > 0) & (contact[:, 1:].max(-1).values > 0))
                    pos.append(float((nxt[:, st.OP] - ref["states"][:, st.OP]).norm()))
                    from .rotations import log, mul, conj

                    angles.append(
                        float(log(mul(conj(ref["states"][:, st.OQ]), nxt[:, st.OQ])).norm())
                    )
                    scores.append(float(rr))
                    trace.append(nxt[0].cpu().numpy())
                    failed = bool(failure(nxt, ref)[0] | ~info["valid"][0])
                    if failed:
                        break
                    runner.history = torch.cat(
                        (runner.history[:, 1:], st.features(nxt)[:, None]), 1
                    )
                # Fixed denominator includes unexecuted failed tail; report hand/object separately.
                reports.append(
                    dict(
                        clip=lib.paths[i],
                        object_id=oid,
                        failed=failed,
                        executed=len(scores),
                        planned=n,
                        normalized_return=sum(scores) / (4 * n),
                        object_position_rmse=float(np.sqrt(np.mean(np.square(pos)))),
                        object_rotation_rmse=float(np.sqrt(np.mean(np.square(angles)))),
                        opposed_contact_fraction=contact_count / n,
                        success=bool(not failed and np.mean(pos) < 0.04 and np.mean(angles) < 0.4),
                    )
                )
                if output:
                    out = Path(output)
                    out.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        out / f"rollout_{i:04d}.npz",
                        states=np.asarray(trace),
                        initial_state=initial_state,
                        reference=c["states"].cpu().numpy(),
                    )
        finally:
            runner.env.close()
    actor.train()
    return dict(
        split=split,
        requested_limit=limit,
        evaluated_clips=len(reports),
        available_clips=len(lib.clips),
        clips=reports,
        success_rate=float(np.mean([r["success"] for r in reports])),
        failure_rate=float(np.mean([r["failed"] for r in reports])),
    )
