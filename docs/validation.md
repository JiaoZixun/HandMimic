# Validation record — 2026-11-05

Before the formal run: 6 physics/model checks passed in the shared runtime on physical GPU 1. These covered native/Warp control parity, FK, exact action memory, fitting real simulator windows, reset boundaries and contact-gated rewards. The earlier 32-environment pilot completed 30 iterations; train evaluation on 3 clips was 0% success and 1/3 early failure. This pilot was an engineering check, not manipulation success.

The subsequent 2048-environment implementation changed replay to a GPU ring and cached certified reset candidates. At the user's request no further smoke/test run was performed. Ruff and Python syntax compilation passed; the formal run itself started directly. Its source snapshot and data checksums are in `runs/formal_inspire_2048_3h_20261105`.

Formal run: 2048 parallel worlds; physical GPU 1 only; 180-minute wall clock training; one geometry-conditioned joint hand/object WM; right Inspire / YCB object 1; train 20 clips and test 4 clips. Train evaluation is capped at 100 unique clips (actual 20 for this object). Metrics have not yet established stable grasping. Final scoring, fresh-rollout dynamics baselines and two synchronized MANO/URDF/physics videos are scheduled as explicit subprocess stages after training.

Status and metrics must be read from `pipeline_status.json`, `progress.json`, and eventually `EVALUATION.md`; this record does not claim that an unfinished stage has passed.
