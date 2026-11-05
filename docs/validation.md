# Validation record — 2026-11-05

Before the formal run: 6 physics/model checks passed in the shared runtime on physical GPU 1. These covered native/Warp control parity, FK, exact action memory, fitting real simulator windows, reset boundaries and contact-gated rewards. The earlier 32-environment pilot completed 30 iterations; train evaluation on 3 clips was 0% success and 1/3 early failure. This pilot was an engineering check, not manipulation success.

The subsequent 2048-environment implementation changed replay to a GPU ring and cached certified reset candidates. At the user's request no further smoke/test run was performed. Ruff and Python syntax compilation passed; the formal run itself started directly. Its Git provenance and data checksums are in `runs/formal_inspire_2048_3h_20261105`. Source copies were removed at the user’s request; all stages execute current repository code.

Formal run: 2048 parallel worlds; physical GPU 1 only; 180-minute planned budget, stopped by user after about 134 minutes; one geometry-conditioned joint hand/object WM; right Inspire / YCB object 1; train 20 clips and test 4 clips. Train evaluation is capped at 100 unique clips (actual 20 for this object). The last logged iteration was 1563, while the evaluated complete checkpoint is iteration 1549 (1,550 completed updates; 50,790,400 environment transitions). Train threshold success is 2/20 (10%) and test is 0/4; early failure rates are 40% and 50%. These threshold results do not establish stable grasping; one train success has no opposed contact. Fresh-rollout dynamics checks and corrected MANO/URDF/physics videos accompany these results.

Status and metrics must be read from `pipeline_status.json`, `progress.json`, and eventually `EVALUATION.md`; this record does not claim that an unfinished stage has passed.

The frozen MANO animation was traced to uploading vertices while another renderer’s OpenGL context was current. Explicitly binding MANO’s own context fixes the upload. A two-context render regression checks that translating mesh vertices visibly changes the rendered segmentation centroid; it passed on GPU 1 (1 test).
