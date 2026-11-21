"""Export baseline/modified training curves and measured evaluation results.

Run in the project container after training and inference:
    python3 reports/scale_comparison/analyze.py
"""

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/scale_comparison"
OUT.mkdir(parents=True, exist_ok=True)


def analyze(name):
    path = ROOT / "logs" / name
    events = EventAccumulator(str(path), size_guidance={"scalars": 0})
    events.Reload()
    values = events.Scalars("Train/mean_reward")
    x = np.array([v.step for v in values])
    y = np.array([v.value for v in values])
    log_name = "training_source.log" if name == "baseline" else "training.log"
    log = (path / log_name).read_text(encoding="utf-8")
    duration = re.search(r"Обучение завершено за (\d+) с", log)
    if not duration:
        raise RuntimeError(f"Training not complete: {name}")
    evaluation = (path / "inference_10.log").read_text(encoding="utf-8")
    match = re.search(r"success rate = (\d+)/(\d+)", evaluation)
    if not match or int(match[2]) != 10:
        raise RuntimeError(f"Evaluation not complete: {name}")
    rows = []
    for line in evaluation.splitlines():
        ep = re.search(r"(\d+)/10: reward = ([\d.]+)", line)
        if not ep:
            continue
        distance, threshold = map(float, re.findall(r" = ([\d.]+)", line)[-2:])
        rows.append([int(ep[1]), float(ep[2]), distance, threshold])
    if len(rows) != 10:
        raise RuntimeError(f"Expected ten episode records: {name}")
    with (OUT / f"{name}_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward", "distance_m_rounded", "threshold_m"])
        w.writerows(rows)
    with (OUT / f"{name}_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "mean_reward", "wall_time"])
        w.writerows((v.step, v.value, v.wall_time) for v in values)
    windows = {}
    for label, data in [("last_50", y[-50:]), ("previous_50", y[-100:-50])]:
        windows[label] = dict(mean=float(data.mean()), std=float(data.std()),
                              min=float(data.min()), max=float(data.max()))
    differences = np.diff(y[-100:])
    result = dict(final_iteration=int(x[-1]), final_mean_reward=float(y[-1]),
                  training_seconds=int(duration[1]), successes=int(match[1]),
                  episodes=int(match[2]), windows=windows,
                  last_100_diff_std=float(differences.std()),
                  eval_mean_reward=float(np.mean([r[1] for r in rows])))
    return x, y, result


baseline_x, baseline_y, baseline = analyze("baseline")
modified_x, modified_y, modified = analyze("max_iters_500")
a = json.loads((ROOT / "logs/baseline/config.json").read_text())
b = json.loads((ROOT / "logs/max_iters_500/config.json").read_text())
config_diff = {k: {"baseline": a.get(k), "modified": b.get(k)}
               for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
assert set(config_diff) == {"max_iterations"}, config_diff
summary = dict(baseline=baseline, max_iters_500=modified, config_diff=config_diff,
               reward_delta=modified["final_mean_reward"] - baseline["final_mean_reward"],
               reward_delta_percent=100 * (modified["final_mean_reward"] /
                                          baseline["final_mean_reward"] - 1),
               time_delta_seconds=modified["training_seconds"] - baseline["training_seconds"],
               time_delta_percent=100 * (modified["training_seconds"] /
                                        baseline["training_seconds"] - 1))
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

fig, ax = plt.subplots(figsize=(10, 4.5))
for x, y, color, label in [(baseline_x, baseline_y, "#1f77b4", "baseline (1001 iterations)"),
                            (modified_x, modified_y, "#d86816", "max_iters_500")]:
    ax.plot(x, y, color=color, alpha=.25, linewidth=.8)
    ax.plot(x[49:], np.convolve(y, np.ones(50)/50, "valid"),
            color=color, linewidth=2, label=label)
ax.axvline(499, color="#777777", linestyle="--", linewidth=.8)
ax.set(xlabel="Training iteration", ylabel="Mean reward",
       title="PandaPickCube: baseline vs max_iters_500")
ax.grid(alpha=.2)
ax.legend(title="Raw values + rolling mean over 50 iterations")
fig.tight_layout()
fig.savefig(OUT / "learning_comparison.png", dpi=160)
print(json.dumps(summary, indent=2))
