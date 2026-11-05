"""Five finger/object collision labels from native and batched contact buffers."""

import numpy as np
import torch
import warp as wp


def geom_fingers(model):
    out = np.full(model.ngeom, -1, np.int32)
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    for g in range(model.ngeom):
        name = model.body(int(model.geom_bodyid[g])).name
        if name == "object":
            out[g] = 5
        else:
            for i, f in enumerate(fingers):
                if name.startswith(f):
                    out[g] = i
    return out


class ContactReader:
    def __init__(self, env):
        self.env = env
        self.kind = geom_fingers(env.model)
        if env.backend == "warp":
            import warp as wp

            self.wp = wp
            self.kinds = wp.array(self.kind, dtype=wp.int32, device=str(env.device))
            self.labels = torch.zeros(env.n, 5, device=env.device, dtype=torch.int32)
            self.out = wp.from_torch(self.labels, dtype=wp.int32)

    def clear(self):
        if self.env.backend == "warp":
            self.labels.zero_()
        else:
            self.labels = torch.zeros(self.env.n, 5, device=self.env.device)

    def collect(self):
        if self.env.backend == "native":
            for i, d in enumerate(self.env.datas):
                for c in d.contact[: d.ncon]:
                    a, b = self.kind[c.geom1], self.kind[c.geom2]
                    if c.dist <= 0 and ((a == 5 and 0 <= b < 5) or (b == 5 and 0 <= a < 5)):
                        self.labels[i, b if a == 5 else a] = 1
        else:
            d = self.env.sim.wp_data
            self.wp.launch(
                _collect,
                dim=d.naconmax,
                inputs=[
                    d.nacon,
                    d.contact.worldid,
                    d.contact.geom,
                    d.contact.dist,
                    self.kinds,
                    self.out,
                ],
                device=str(self.env.device),
            )

    def read(self):
        return self.labels.float().clone()


# Warp is part of the shared DexEffect runtime; only contact reduction uses a kernel.


@wp.kernel
def _collect(
    n: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    geom: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=wp.float32),
    kind: wp.array(dtype=wp.int32),
    out: wp.array2d(dtype=wp.int32),
):
    i = wp.tid()
    if i < n[0] and dist[i] <= 0.0:
        g = geom[i]
        if g[0] >= 0 and g[1] >= 0:
            a, b = kind[g[0]], kind[g[1]]
            if a == 5 and b >= 0 and b < 5:
                wp.atomic_max(out, world[i], b, 1)
            elif b == 5 and a >= 0 and a < 5:
                wp.atomic_max(out, world[i], a, 1)
