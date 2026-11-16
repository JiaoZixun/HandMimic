# Implementation references

Inspected on 2026-11-05. Reference checkouts are ignored; no pretrained model download is required.

| Source | Commit / link | Used for |
|---|---|---|
| [SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) | `f8f60d7bbdba68468c050ef100af02d752ca238e` | `world_model/wm_trainer.py`, `imagination/objective.py`: simulator replay, multi-step loss, differentiable policy objective and lambda return |
| [humanoid-amp-ppo](https://github.com/shuayyy/humanoid-amp-ppo) (README now calls it humanoid-mimic) | `681874bab20273ba9211cb92d5ff108900ce3490` | `rl/supermimic/features.py`, `world_model.py`, `reward.py`: joint robot/object state in box lift |
| [Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic) | local DexEffect checkout `3a7c1a33fd8e5c6cc047e381ea9309da96553c27` | Readme and dexterous task/controller implementation; reference residual and contact objectives |
| [DexTrack](https://github.com/Meowuu7/DexTrack) | HEAD queried `1005fad6158c3fa0e4e8df01323de2f62d539f7a` | README single/multiple kinematic HOI tracking and cumulative residual interface |
| [DexMimicGen](https://github.com/NVlabs/dexmimicgen) | HEAD queried `940e8a1b3ad70eb1925ada6b364b197de6bb2af9` | README task/data structure; its BC training is not used |

HandMimic implements its own Inspire state, dynamics, replay, rewards and trainer. It does not import humanoid state sizes or copy the above task trainers. The SuperMimic MIT license is preserved in `SuperMimic-LICENSE`.

Inspire URDF/meshes originate from [dex-retargeting](https://github.com/dexsuite/dex-retargeting) commit `3f56141bc8bd2760d5e452e382937269554ebb21`; their license is preserved at `assets/robots/inspire_hand/LICENSE.txt`. The retargeting library is an external local dependency. No GPL DexYCB example source is copied.

DexEffect provides the existing Python runtime, MJLab checkout, and external object hull assets. Current MJLab commit: `0fb8a68` (see `hm doctor` for the actual import location). DexYCB, YCB object files and MANO parameters remain external under their original terms.

The `origin-supermimic` branch adds an isolated paper-tracking implementation in
`src/handmimic/origin_supermimic/`. Its replay and schedule files directly adapt the
MIT SuperMimic-Repro-Sim2Real files pinned above; the mathematical heads and learning
loop follow that reproduction and the paper. This source is a third-party reproduction,
not an author-official release. See `docs/ORIGIN_SUPERMIMIC.md` for exact paper settings,
implementation choices, Inspire morphology adaptations, and license attribution.

The functional contact experiment uses external DexRetargeting 0.5.0 and its
Inspire, Shadow, Ability, Schunk SVH, LEAP and Allegro hand assets. Original license
files remain alongside those external assets (including Shadow's GPL license);
no additional robot meshes are distributed in this repository. The external
MuJoCo Menagerie `tetheria_aero_hand_open` assets retain their Apache-2.0 license.
The generated Aero URDF and derived mesh/surface caches are ignored experiment
artifacts. That conversion preserves the rigid kinematic tree only, not the
source tendons, springs or actuation. See `docs/FUNCTIONAL_CONTACT_20261116.md`.
