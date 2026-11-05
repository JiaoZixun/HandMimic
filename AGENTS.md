# Repository workflow

- Use Git for subsequent code, configuration, test, and documentation changes.
- The canonical remote is `https://github.com/JiaoZixun/HandMimic.git`; the main branch is `main`.
- Inspect the working tree before editing, preserve unrelated changes, and commit coherent completed changes with descriptive messages. Synchronize the remote as requested by the user.
- Do not force-push or rewrite shared history unless explicitly requested.
- Keep DexYCB data, MANO parameters, local environments, reference checkouts, checkpoints, replay caches, logs, and generated videos outside version control. Preserve asset attribution and license files.

# Experiment constraints

- Run all GPU experiments on physical GPU 1. Use `scripts/hm` or set `CUDA_VISIBLE_DEVICES=1` before importing CUDA libraries; logical `cuda:0` then refers to physical GPU 1.
- Reuse `/data1/jiaozx/DexEffect/.venv/bin/python`; do not recreate the environment or download Torch without a specific need and user instruction.
- Do not interrupt an ongoing formal training run to perform repository maintenance.
- Execute the current repository code directly. Do not copy source code into `runs`; record Git revisions and file checksums for provenance instead. Keep `runs` for configuration and generated experiment artifacts.
- The user requested direct formal training without additional smoke runs. Report the checks actually performed and do not present unfinished training or evaluation as completed.
