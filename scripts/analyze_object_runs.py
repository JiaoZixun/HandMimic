#!/usr/bin/env python
"""Summarize completed object runs without loading CUDA or changing their artifacts."""

import argparse
import json
from pathlib import Path
import statistics


def analyze(run):
    result = json.loads((run / "training_result.json").read_text())
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    # Report ordinary actor/critic updates separately from warmup and scheduled diagnostics.
    ordinary = [item for item in metrics if item.get("effective_actor_updates", 0) > 1
                and item.get("diagnostic_seconds", 0) < 0.1]
    steady = ordinary[1:] or ordinary
    speed = statistics.median(item["env_steps_per_second"] for item in steady) if steady else None
    seconds = statistics.median(item["seconds"] for item in steady) if steady else None
    report = dict(run=str(run), completed=result["completed"],
                  completed_iterations=result["completed_iterations"],
                  ordinary_actor_update_samples=len(steady),
                  ordinary_seconds_median=seconds, ordinary_env_steps_per_second_median=speed,
                  max_contact_fraction=max(item["contact_fraction"] for item in metrics),
                  max_bearing_fraction=max(item["bearing_fraction"] for item in metrics),
                  max_random_start_fraction=max(item.get("random_start_fraction", 0) for item in metrics),
                  splits={})
    for split in ("train", "val", "test"):
        data = json.loads((run / f"eval_{split}" / "report.json").read_text())
        report["splits"][split] = {key: data[key] for key in (
            "evaluated_clips", "evaluated_episodes", "first_contact_rate", "opposed_load_rate",
            "bearing_012s_rate", "grasp_2s_success_rate", "transport_success_rate")}
        report["splits"][split]["mean_unexecuted_reference_seconds"] = statistics.mean(
            item["unexecuted_reference_seconds"] for item in data["clips"])
        reasons = {}
        for item in data["clips"]:
            reason = item["failure_reason"]
            reasons[reason] = reasons.get(reason, 0) + 1
        report["splits"][split]["termination_reasons"] = reasons
    for filename in ("gradient_validation.json", "wm_validation.json"):
        path = run / filename
        if path.exists():
            report[filename.removesuffix(".json")] = json.loads(path.read_text())
    report["interpretation"] = (
        "尚无真实承载：后段随机起点无法形成，不能声称后续搬运策略已学会。"
        if report["max_bearing_fraction"] == 0 else
        "已采集真实承载；完整桌面抓取和搬运能力仍以独立评估的成功率为准。")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [analyze(run) for run in args.runs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
