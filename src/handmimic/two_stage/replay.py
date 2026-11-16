"""Finite real-transition windows, balanced by contact regime and isolated by source."""

import torch


class WindowReplay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.batches = []

    def add(self, batch):
        self.batches.append({k: v.detach().cpu() for k, v in batch.items()})
        while (
            len(self.batches) > 1
            and sum(b["state"].shape[0] * b["state"].shape[1] for b in self.batches) > self.capacity
        ):
            self.batches.pop(0)

    def sample(self, n, window, device):
        candidates = []
        for bidx, b in enumerate(self.batches):
            length, worlds = b["state"].shape[:2]
            for t in range(length - window + 1):
                valid = torch.ones(worlds, dtype=torch.bool)
                if window > 1:
                    valid &= ~(
                        b["terminated"][t : t + window - 1]
                        | b["truncated"][t : t + window - 1]
                        | b["handover"][t : t + window - 1]
                    ).any(0)
                rows = torch.nonzero(valid).flatten()
                for row in rows.tolist():
                    candidates.append((bidx, t, row, int(b["regime"][t, row])))
        if not candidates:
            raise ValueError("no complete same-episode WM windows")
        groups = sorted({c[3] for c in candidates})
        chosen = []
        for i in range(n):
            group = groups[i % len(groups)]
            pool = [c for c in candidates if c[3] == group]
            chosen.append(pool[int(torch.randint(len(pool), (1,)))])
        return {
            key: torch.stack(
                [self.batches[b][key][t : t + window, row] for b, t, row, _ in chosen], 1
            ).to(device)
            for key in self.batches[0]
        }
