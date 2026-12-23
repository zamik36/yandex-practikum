"""Verify both logged runs and re-evaluate their checkpoints on dataset/eval."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from train_bc import BCPolicy, DataLoader, EpisodeDataset, cache_dataset, evaluate


def read_run(name):
    events = EventAccumulator(str(ROOT / "logs" / name)).Reload()
    series = {}
    for tag in ("train/loss", "eval/loss"):
        points = events.Scalars(tag)
        assert [p.step for p in points] == list(range(1, 101))
        assert all(math.isfinite(p.value) for p in points)
        series[tag] = [p.value for p in points]
    return series


def summarize(name, series, model, loader, device):
    train, val = series["train/loss"], series["eval/loss"]
    best = val.index(min(val)) + 1
    result = dict(final_train=train[-1], final_eval=val[-1], best_eval=min(val),
                  best_epoch=best, final_vs_min_pct=100 * (val[-1] / min(val) - 1))
    for key, values in series.items():
        result[key + "_by_decade"] = [mean(values[i:i+10]) for i in range(0, 100, 10)]
    for ckpt, epoch in [("best", best), ("last", 100)]:
        path = ROOT / "logs" / name / "checkpoints" / (ckpt + ".pt")
        weights = torch.load(path, weights_only=True, map_location="cpu")
        assert weights["epoch"] == epoch
        assert math.isclose(weights["train_loss"], train[epoch-1], rel_tol=1e-6)
        assert math.isclose(weights["eval_loss"], val[epoch-1], rel_tol=1e-6)
        model.load_state_dict(weights["model_state_dict"], strict=True)
        del weights
        mse = evaluate(model, loader, torch.nn.MSELoss(), device)
        result[ckpt + "_local_eval"] = mse
        print(name, ckpt, epoch, "logged", val[epoch-1], "on local eval", mse, flush=True)
    return result


def main():
    runs = {name: read_run(name) for name in ("bc_1k", "bc_10k")}
    with (OUT / "loss.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "bc_1k_train", "bc_1k_eval", "bc_10k_train", "bc_10k_eval"])
        for i in range(100):
            writer.writerow([i+1, *(values[i] for run in runs.values() for values in run.values())])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    original = EpisodeDataset(str(ROOT / "dataset" / "eval"))
    cached = cache_dataset(original, num_workers=4)
    assert len(cached) == 9299
    for i in [0, 27, 128, 4096, len(cached)-1]:
        for before, after in zip(original[i], cached[i], strict=True):
            assert torch.equal(before, after)
    loader = DataLoader(cached, batch_size=64, shuffle=False, pin_memory=device == "cuda")
    model = BCPolicy(pretrained=False).to(device)
    results = {name: summarize(name, run, model, loader, device) for name, run in runs.items()}
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    with (OUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", *results.keys()])
        for field in ("final_train", "final_eval", "best_eval", "best_epoch",
                      "best_local_eval", "last_local_eval"):
            writer.writerow([field, *(r[field] for r in results.values())])


if __name__ == "__main__":
    main()
