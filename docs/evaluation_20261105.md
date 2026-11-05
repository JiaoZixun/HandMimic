# HandMimic evaluation — 2026-11-05

Training was stopped by the user after approximately 134 minutes. The evaluated checkpoint is `latest.pt`, iteration 1549 (1,550 completed updates; 50,790,400 simulator transitions). The last training log reached iteration 1563 / 51,249,152 transitions; those later weights were not saved. The configured 180-minute budget was not completed.

One joint hand/object WM; Inspire right hand; YCB object 1; physical GPU 1; 2048 training worlds. Evaluation and rendering use the current repository code directly. No source code is stored under `runs`.

## Closed-loop evaluation

| Split | Unique clips | Threshold passes | Early failures | Mean position RMSE | Mean rotation RMSE | Mean opposed contact |
|---|---:|---:|---:|---:|---:|---:|
| train | 20 | 2/20 (10%) | 8/20 (40%) | 14.08 cm | 1.142 rad | 4.72% |
| test | 4 | 0/4 (0%) | 2/4 (50%) | 17.19 cm | 1.147 rad | 0.26% |

Train evaluation was capped at 100 unique sequences; this object/right-hand subset contains only 20. All 4 available test sequences were evaluated. Threshold passing means no early failure, mean position error <4 cm and mean rotation error <0.4 rad; it is not a grasping certification. One of the two train passes has zero opposed-contact fraction.

Position/rotation RMSE above is the unweighted average of each clip's executed-prefix RMSE. Failed tails are included as zero reward in normalized return; they are not counted as zero pose error.

## Fresh-rollout world-model checks

512 sampled legal windows per horizon on fresh simulator rollouts, no model fitting during evaluation. Values below use windows that contain finger/object contact. Initial-WM results use identical transitions and are retained in the full JSON reports.

| Split | Steps | Contact windows | WM position RMSE | Constant velocity | Frozen object | Contact precision / recall |
|---|---:|---:|---:|---:|---:|---:|
| train | 1 | 206 | 0.083 cm | 0.071 cm | 0.434 cm | 91.5% / 87.4% |
| train | 4 | 220 | 0.316 cm | 0.579 cm | 1.641 cm | 94.0% / 86.7% |
| train | 8 | 263 | 0.575 cm | 1.669 cm | 2.983 cm | 94.1% / 88.0% |
| train | 32 | 331 | 1.626 cm | 8.188 cm | 8.354 cm | 93.4% / 86.4% |
| test | 1 | 160 | 0.108 cm | 0.059 cm | 0.198 cm | 68.5% / 63.9% |
| test | 4 | 209 | 0.589 cm | 0.503 cm | 0.754 cm | 69.5% / 63.6% |
| test | 8 | 245 | 1.162 cm | 1.281 cm | 1.248 cm | 70.5% / 66.3% |
| test | 32 | 352 | 3.735 cm | 6.038 cm | 4.769 cm | 66.1% / 68.0% |

The WM improves 8/32-step contact-motion prediction relative to both simple baselines. Generalization is limited: test 1/4-step contact predictions do not beat constant velocity, and test 32-step object rotation RMSE is approximately 0.77 rad. Good prediction of the policy's existing interactions does not imply that its controller can create stable grasps. The low closed-loop task results and sparse opposed contacts remain the main limitation.

## Visualization

Fixed first train and first test sequence, chosen independently of outcome. Each 1536×480, 50 fps video shows synchronized MANO kinematics / URDF retarget kinematics / actual MuJoCo physics controlled by the WM-trained policy. Test failure is marked and its terminal pose held through the unexecuted tail.

- `train_triptych.mp4` (104 frames), `train_triptych_timeline.png`.
- `test_triptych.mp4` (117 frames), `test_triptych_timeline.png`.

MANO mesh uploads now activate the owning renderer's OpenGL context. This fixes the original video's frozen human hand without changing source trajectories. The two-context render regression passed; multi-timepoint preview images were visually inspected.

## Code and provenance

Current Git repository code is used by all stages. Training baseline: `5c2adbe`. The obsolete `runs/.../code` copy was removed at the user's request; Git revisions and checksums remain. Generated data, checkpoints, JSON and videos remain local and ignored by Git.
