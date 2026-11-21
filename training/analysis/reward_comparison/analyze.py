"""Analyze measured reward experiments; run in the project container."""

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
OUT = Path(__file__).resolve().parent
NAMES = ["baseline", "box_target_strong", "qpos_strong"]


def read_run(name):
    folder = ROOT / "logs" / name
    e = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    e.Reload()
    values = e.Scalars("Train/mean_reward")
    log = (folder / ("training_source.log" if name == "baseline" else "training.log")).read_text(encoding="utf-8")
    seconds = re.search(r"Обучение завершено за (\d+) с", log)
    assert seconds, f"Training incomplete: {name}"
    evaluation = (folder / "inference_10.log").read_text(encoding="utf-8")
    sr = re.search(r"success rate = (\d+)/(\d+)", evaluation)
    assert sr and sr[2] == "10", f"Evaluation incomplete: {name}"
    episodes = []
    for line in evaluation.splitlines():
        ep = re.search(r"(\d+)/10: reward = ([\d.]+)", line)
        if ep:
            distance, threshold = map(float, re.findall(r" = ([\d.]+)", line)[-2:])
            episodes.append([int(ep[1]), float(ep[2]), distance, threshold])
    assert len(episodes) == 10
    with (OUT / f"{name}_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward_default_weights", "distance_m_rounded", "threshold_m"])
        w.writerows(episodes)
    with (OUT / f"{name}_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "mean_reward", "wall_time"])
        w.writerows((v.step, v.value, v.wall_time) for v in values)
    x = np.array([v.step for v in values])
    y = np.array([v.value for v in values])
    result = dict(final_iteration=int(x[-1]), final_mean_reward=float(y[-1]),
                  training_seconds=int(seconds[1]), successes=int(sr[1]), episodes=10,
                  inference_mean_reward_default_weights=float(np.mean([r[1] for r in episodes])),
                  last50_mean=float(y[-50:].mean()), previous50_mean=float(y[-100:-50].mean()),
                  last50_std=float(y[-50:].std()),
                  max_final_distance_m_rounded=max(r[2] for r in episodes),
                  mean_final_distance_m_rounded=float(np.mean([r[2] for r in episodes])))
    result["component_last50_means"] = {}
    for tag in e.Tags()["scalars"]:
        if tag.startswith("Episode/"):
            result["component_last50_means"][tag] = float(np.mean([v.value for v in e.Scalars(tag)[-50:]]))
    return x, y, result


def main():
    curves = {}
    results = {}
    for name in NAMES:
        x, y, results[name] = read_run(name)
        curves[name] = (x, y)
    baseline_cfg = json.loads((ROOT / "logs/baseline/config.json").read_text())
    baseline_env = json.loads((OUT / "default_env_config.json").read_text())
    for name, key, value in [("box_target_strong", "box_target", 40.0),
                             ("qpos_strong", "robot_target_qpos", 30.0)]:
        p = ROOT / "logs" / name
        assert json.loads((p / "config.json").read_text()) == baseline_cfg
        env = json.loads((p / "env_config.json").read_text())
        expected = json.loads(json.dumps(baseline_env))
        expected["reward_config"]["scales"][key] = value
        assert env == expected, f"Unexpected environment differences: {name}"
        results[name]["changed_weight"] = {key: value}
        results[name]["reward_delta_percent_vs_baseline"] = 100 * (
            results[name]["final_mean_reward"] / results["baseline"]["final_mean_reward"] - 1)
        results[name]["sr_delta_percentage_points"] = 10 * (
            results[name]["successes"] - results["baseline"]["successes"])
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    colors = ["#1f77b4", "#e18120", "#b02b47"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for name, color in zip(NAMES, colors):
        x, y = curves[name]
        ax.plot(x, y, color=color, alpha=.2, linewidth=.7)
        ax.plot(x[49:], np.convolve(y, np.ones(50)/50, "valid"), color=color, label=name)
    ax.set(xlabel="Training iteration", ylabel="Mean reward (different reward weights)",
           title="PandaPickCube: reward optimization")
    ax.grid(alpha=.2)
    ax.legend(title="Raw values + 50-iteration rolling mean")
    fig.tight_layout()
    fig.savefig(OUT / "learning_comparison.png", dpi=160)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(NAMES, [results[n]["final_mean_reward"] for n in NAMES], color=colors)
    axes[0].set(title="Final training mean reward", ylabel="Different reward functions")
    axes[1].bar(NAMES, [results[n]["successes"] for n in NAMES], color=colors)
    axes[1].set(title="Independent task success", ylabel="Successful episodes out of 10", ylim=(0, 11))
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=.2)
    for i, name in enumerate(NAMES):
        axes[1].text(i, results[name]["successes"]+.15, f'{results[name]["successes"]}/10', ha="center")
    fig.tight_layout()
    fig.savefig(OUT / "reward_vs_success.png", dpi=160)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
