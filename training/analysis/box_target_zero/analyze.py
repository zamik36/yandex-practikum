"""Evaluate the preregistered criteria against completed runs."""

import csv
import hashlib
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


def read_run(name):
    p = ROOT / "logs" / name
    events = EventAccumulator(str(p), size_guidance={"scalars": 0})
    events.Reload()
    points = events.Scalars("Train/mean_reward")
    training = (p / ("training_source.log" if name == "baseline" else "training.log")).read_text(encoding="utf-8")
    duration = re.search(r"Обучение завершено за (\d+) с", training)
    assert duration, "Training not complete"
    evaluation = (p / "inference_10.log").read_text(encoding="utf-8")
    sr = re.search(r"success rate = (\d+)/(\d+)", evaluation)
    assert sr and int(sr[2]) == 10
    grasps = re.search(r"захватов (\d+)/(\d+)", evaluation)
    episodes = []
    for line in evaluation.splitlines():
        ep = re.search(r"(\d+)/10: reward = ([\d.]+)", line)
        if ep:
            distance, threshold = map(float, re.findall(r" = ([\d.]+)", line)[-2:])
            episodes.append([int(ep[1]), float(ep[2]), distance, threshold])
    assert len(episodes) == 10
    with (OUT / f"{name}_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["episode", "reward_default_weights", "distance_m_rounded", "threshold_m"])
        w.writerows(episodes)
    with (OUT / f"{name}_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["iteration", "mean_reward", "wall_time"])
        w.writerows((v.step, v.value, v.wall_time) for v in points)
    y = np.array([v.value for v in points])
    summary = dict(final_iteration=points[-1].step, final_mean_reward=float(y[-1]),
                   training_seconds=int(duration[1]), successes=int(sr[1]), episodes=10,
                   grasps=int(grasps[1]), inference_mean_reward_default_weights=float(np.mean([r[1] for r in episodes])),
                   last50_mean=float(y[-50:].mean()), previous50_mean=float(y[-100:-50].mean()),
                   last50_std=float(y[-50:].std()))
    summary["component_last50_means"] = {
        tag: float(np.mean([v.value for v in events.Scalars(tag)[-50:]]))
        for tag in events.Tags()["scalars"] if tag.startswith("Episode/")}
    return np.array([v.step for v in points]), y, summary


def main():
    prereg = json.loads((OUT / "preregistration.json").read_text())
    metadata = json.loads((ROOT / "logs/box_target_zero/experiment.json").read_text())
    assert prereg["registered_at"] < metadata["training_started_at"]
    assert hashlib.sha256((OUT / "hypothesis.md").read_bytes()).hexdigest() == prereg["hypothesis_sha256"]
    assert hashlib.sha256((ROOT / "train.py").read_bytes()).hexdigest() == prereg["original_train_sha256"]
    baseline_cfg = json.loads((ROOT / "logs/baseline/config.json").read_text())
    assert baseline_cfg == json.loads((ROOT / "logs/box_target_zero/config.json").read_text())
    expected = json.loads((OUT / "default_env_config.json").read_text())
    expected["reward_config"]["scales"]["box_target"] = 0.0
    assert expected == json.loads((ROOT / "logs/box_target_zero/env_config.json").read_text())
    bx, by, baseline = read_run("baseline")
    x, y, result = read_run("box_target_zero")
    reward_ok = result["final_mean_reward"] <= prereg["mean_reward_upper_bound"]
    sr_ok = result["successes"] <= prereg["successes_upper_bound"]
    metrics = dict(baseline=baseline, box_target_zero=result,
                   preregistered_criteria=dict(mean_reward_upper_bound=prereg["mean_reward_upper_bound"],
                                              successes_upper_bound=prereg["successes_upper_bound"]),
                   reward_prediction_confirmed=reward_ok, sr_prediction_confirmed=sr_ok,
                   conclusion="confirmed" if reward_ok and sr_ok else "partially_confirmed" if reward_ok or sr_ok else "not_confirmed",
                   reward_delta=result["final_mean_reward"]-baseline["final_mean_reward"],
                   reward_delta_percent=100*(result["final_mean_reward"]/baseline["final_mean_reward"]-1),
                   sr_delta_percentage_points=10*(result["successes"]-baseline["successes"]),
                   time_delta_seconds=result["training_seconds"]-baseline["training_seconds"])
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for xx, yy, label, color in [(bx, by, "baseline", "#1f77b4"), (x, y, "box_target_zero", "#d86816")]:
        ax.plot(xx, yy, color=color, alpha=.25, linewidth=.7)
        ax.plot(xx[49:], np.convolve(yy, np.ones(50)/50, "valid"), color=color, label=label)
    ax.axhline(prereg["mean_reward_upper_bound"], color="#555555", linestyle="--", label="Preregistered reward upper bound")
    ax.set(xlabel="Training iteration", ylabel="Mean reward (different reward functions)")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT / "learning_comparison.png", dpi=160)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, vals, title in [(axes[0], [baseline["final_mean_reward"],result["final_mean_reward"]], "Final training mean reward"),
                            (axes[1], [baseline["successes"],result["successes"]], "Task success out of 10")]:
        ax.bar(["baseline", "box_target_zero"], vals, color=["#1f77b4", "#d86816"])
        ax.set_title(title);ax.grid(axis="y",alpha=.2);ax.set_ylim(0,max(vals)*1.2)
        for i,value in enumerate(vals):ax.text(i,value+max(vals)*.03,f'{value:.2f}' if ax is axes[0] else f'{value}/10',ha="center")
    axes[1].axhline(3, color="#555555", linestyle="--", label="Preregistered SR upper bound")
    axes[1].legend();fig.tight_layout();fig.savefig(OUT / "reward_vs_success.png", dpi=160)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
