"""Check the initial positions in lesson 4 by replaying the RNG and matching first actions."""
import json
import re
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from collect_data import load_rl_policy
from env import PandaPickCubeEnv


OUT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def first_actions(name):
    parts = []
    for path in sorted(Path("dataset", name, "data").rglob("*.parquet")):
        table = pq.read_table(pa.BufferReader(path.read_bytes()), columns=["frame_index", "action"])
        vals = table["action"].combine_chunks().flatten().to_numpy().reshape(-1, 8)
        parts.append(vals[table["frame_index"].to_numpy() == 0])
    return np.concatenate(parts)


def initial_positions(name, seed, env, policy):
    recorded = first_actions(name)
    if name == "train_10k":
        # The downloaded set has no attempt log. Include spare draws for rejected episodes.
        attempts = 12000
    else:
        log = (OUT / f"{name}.log").read_text()
        attempts = int(re.findall(r"attempts: (\d+)", log)[-1])

    seeds = np.random.RandomState(seed).randint(0, 2**31, size=attempts)
    # Use the actual environment reset, skipping only the camera render.
    states = []
    for episode_seed in seeds:
        env.reset(seed=int(episode_seed))
        states.append(env.get_privileged_state())
    states = np.stack(states)
    with torch.inference_mode():
        predicted = policy(torch.from_numpy(states).to(DEVICE)).cpu().numpy()

    # Each retained episode must match an increasing subsequence of attempted starts.
    i = 0
    kept = []
    errors = []
    for row in recorded:
        distances = np.abs(predicted[i:i+10] - row).max(axis=1)
        offset = int(distances.argmin())
        if distances[offset] > 0.00005:
            raise ValueError(f"{name}, episode {len(kept)}, candidates {distances}")
        i += offset
        kept.append(i)
        errors.append(float(distances[offset]))
        i += 1
    if name != "train_10k":
        assert i == attempts
    # Cube XYZ and target XYZ in the privileged state at t=0.
    positions = states[kept][:, [16, 17, 18, 23, 24, 25]]
    print(name, len(kept), "last matched draw", i, "max error", max(errors), flush=True)
    stats = dict(seed=seed, matched=len(kept), last_draw=i, max_error=max(errors))
    return set(map(tuple, positions)), stats


class ResetOnly(PandaPickCubeEnv):
    def _get_obs(self):
        return None


if __name__ == "__main__":
    env = ResetOnly()
    policy = load_rl_policy("checkpoints/rl_expert.pt", DEVICE)
    try:
        names = sys.argv[1:] or ["eval", "train_1k", "train_10k"]
        seeds = {"eval": 100, "train_1k": 42, "train_10k": 43}
        positions, results = {}, {}
        for name in names:
            positions[name], results[name] = initial_positions(name, seeds[name], env, policy)
        overlaps = {name: len(starts & positions["eval"])
                    for name, starts in positions.items() if name != "eval"}
        print("Shared configurations with eval", overlaps)
        if len(results) == 3:
            (OUT / "starts.json").write_text(json.dumps(
                dict(replay=results, overlaps_with_eval=overlaps), indent=2) + "\n")
    finally:
        env.close()
