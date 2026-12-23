"""Read the three seed=999 inference logs and cross-check 150 outcomes."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MODELS = {
    "bc_1k": "logs/bc_1k/checkpoints/best.pt",
    "bc_10k": "logs/bc_10k/checkpoints/best.pt",
    "rl_expert": "checkpoints/rl_expert.pt",
}
LABELS = {
    "success": "Успех",
    "cube not lifted": "Куб не поднят",
    "cube dropped after lift": "Куб упал после подъёма",
    "target not reached": "Куб поднят, цель не достигнута",
}


def parse(name):
    ckpt = MODELS[name]
    log = (OUT / f"{name}.log").read_text(encoding="utf-8")
    status = (OUT / f"{name}.status").read_text().splitlines()
    assert len(status) == 3 and status[1] == "exit=0", name
    for line in ("Seed: 999", "Episodes: 50", "Checkpoint: " + ckpt, "Device: cuda",
                 "Model: " + ("bc" if name.startswith("bc_") else "rl")):
        assert line in log.splitlines(), line
    rows = []
    for i, result, steps in re.findall(r"^Episode (\d+)/50: (.+?) \((\d+) steps\)$", log, re.M):
        assert int(i) == len(rows) + 1 and 1 <= int(steps) <= 600
        key = result.removeprefix("fail — ")
        assert key in LABELS, result
        assert (key == "success") or (result.startswith("fail — ") and int(steps) == 600)
        rows.append((key, int(steps)))
    counts = Counter(r[0] for r in rows)
    wins = counts["success"]
    assert len(rows) == 50 and f"Success rate: {wins}/50 ({wins*2:.1f}%)" in log
    stats = dict(checkpoint=ckpt, start_utc=status[0], end_utc=status[-1],
                 sha256=hashlib.sha256((ROOT / ckpt).read_bytes()).hexdigest(),
                 sr=wins / 50, counts={k: counts[k] for k in LABELS}, steps=sum(s for _,s in rows))
    return rows, stats


def main():
    losses = json.loads((OUT.parent / "lesson5/metrics.json").read_text())
    episodes, stats = {}, {}
    for model in MODELS:
        episodes[model], stats[model] = parse(model)
        if model in losses:
            for field in ("best_eval", "final_eval", "best_epoch"):
                stats[model][field] = losses[model][field]
    seeds = np.random.RandomState(999).randint(0, 2**31, size=50).tolist()
    assert len(set(seeds)) == 50
    paired = Counter()
    with (OUT / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["episode", "episode_seed", *(key for m in MODELS for key in (m, m+"_steps"))])
        for i, seed in enumerate(seeds):
            a, b, r = (episodes[m][i] for m in MODELS)
            paired[("both" if b[0] == "success" else "only_1k") if a[0] == "success"
                   else ("only_10k" if b[0] == "success" else "neither")] += 1
            writer.writerow([i+1, seed, *a, *b, *r])
    result = dict(seed=999, episodes_per_policy=50, models=stats,
                  paired={k:paired[k] for k in ("both", "only_1k", "only_10k", "neither")})
    data = json.dumps(result, indent=2)
    print(data)
    (OUT / "metrics.json").write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
