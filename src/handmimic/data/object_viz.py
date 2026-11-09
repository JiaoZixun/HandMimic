"""Visualization adapters for object-only policy rollouts."""

from pathlib import Path
import json
import shutil
import tempfile


def _legacy_path(cfg, split, source_id):
    return (
        Path(cfg.paths.label_cache)
        / split
        / (source_id.replace("/", "__") + ".npz")
    )


def prepare_viz(cfg, split):
    import numpy as np

    references = sorted((Path(cfg.paths.cache) / split).glob("*.npz"))
    available, missing = [], []
    for path in references:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) < 103:
                continue
            source_id = str(data["source_id"])
        legacy = _legacy_path(cfg, split, source_id)
        (available if legacy.exists() else missing).append(
            dict(source_id=source_id, reference=str(path), label_cache=str(legacy))
        )
    return dict(split=split, references=len(available) + len(missing), available=available, missing=missing)


def render_triptych(cfg, evaluation, output, width=512, height=480):
    evaluation, output = Path(evaluation), Path(output)
    report = json.loads((evaluation / "report.json").read_text())
    selected = report["clips"][0]
    source_id = selected["source_id"]
    legacy = _legacy_path(cfg, report["split"], source_id)
    if not legacy.exists():
        raise FileNotFoundError(f"legacy HOI cache required for MANO panels: {legacy}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="handmimic-object-viz-") as temp:
        temp = Path(temp)
        viz_reference = temp / "reference.npz"
        shutil.copy2(legacy, viz_reference)
        adjusted = dict(report)
        adjusted["clips"] = [dict(selected, clip=str(viz_reference))]
        adjusted["clock_index"] = 7
        adjusted["task_name"] = "external object-reference clock"
        eval_copy = temp / "evaluation"
        eval_copy.mkdir()
        (eval_copy / "report.json").write_text(json.dumps(adjusted))
        shutil.copy2(evaluation / "rollout_0000.npz", eval_copy / "rollout_0000.npz")
        from ..visualize import render_triptych as render

        result = render(cfg, eval_copy, output, width, height)
    result["source_id"] = source_id
    result["legacy_label_cache"] = str(legacy)
    return result
