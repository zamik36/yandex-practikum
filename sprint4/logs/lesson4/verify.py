"""Run from /workspace after collection, e.g. python3 logs/lesson4/verify.py test_5."""

import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


EXPECTED = {"test_5": 5, "train_1k": 1000, "eval": 200, "train_10k": 10000}
CAMERA = "observation.images.front"
OUT = Path(__file__).parent


def read_columns(folder, columns):
    # Read each file once across the Windows bind mount.
    tables = [pq.read_table(pa.BufferReader(path.read_bytes()), columns=columns)
              for path in sorted(folder.rglob("*.parquet"))]
    return pa.concat_tables(tables).combine_chunks()


def verify(name):
    root = Path("dataset") / name
    expected = EXPECTED[name]
    ds = LeRobotDataset(repo_id="local/practice3", root=str(root))
    meta = ds.meta
    n = meta.total_frames
    print(name, meta.total_episodes, n, meta.fps, flush=True)
    assert meta.total_episodes == expected and meta.fps == 20
    assert meta.info["codebase_version"] == "v3.0" and len(ds) == n
    assert meta.features[CAMERA]["dtype"] == "video"
    assert tuple(meta.features[CAMERA]["shape"]) == (84, 84, 3)
    episodes = read_columns(root / "meta/episodes", [
        "episode_index", "length", "dataset_from_index", "dataset_to_index"
    ])
    lengths = episodes["length"].to_numpy()
    ends = lengths.cumsum()
    starts = ends - lengths
    assert len(lengths) == expected and np.all(lengths > 0) and ends[-1] == n
    np.testing.assert_array_equal(episodes["episode_index"].to_numpy(), np.arange(expected))
    np.testing.assert_array_equal(episodes["dataset_from_index"].to_numpy(), starts)
    np.testing.assert_array_equal(episodes["dataset_to_index"].to_numpy(), ends)
    data = read_columns(root / "data", [
        "episode_index", "frame_index", "action", "observation.state"
    ])
    assert len(data) == n
    np.testing.assert_array_equal(data["episode_index"].to_numpy(),
                                  np.repeat(np.arange(expected), lengths))
    np.testing.assert_array_equal(data["frame_index"].to_numpy(),
                                  np.arange(n) - np.repeat(starts, lengths))
    for key in ["observation.state", "action"]:
        values = data[key].chunk(0)
        assert not values.null_count
        flat = values.flatten().to_numpy()
        assert flat.dtype == np.float32 and len(flat) == 8 * n and np.isfinite(flat).all()
    video_count = 0
    for path in sorted((root / "videos" / CAMERA).rglob("*.mp4")):
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            assert (stream.width, stream.height, stream.average_rate) == (84, 84, 20)
            video_count += stream.frames
    assert video_count == n
    indices = range(n) if name == "test_5" else np.linspace(0, n-1, 11, dtype=int).tolist()
    for i in indices:
        sample = ds[i]
        assert sample["task"]
        image = sample[CAMERA]
        assert image.dtype == torch.float32 and image.shape == (3, 84, 84)
        assert 0 <= image.min() <= image.max() <= 1 and image.std() > 0
        for key in ["observation.state", "action"]:
            assert sample[key].shape == (8,) and sample[key].dtype == torch.float32
    result = dict(name=name, episodes=meta.total_episodes, frames=n, fps=meta.fps,
                  mp4_frames=video_count, parquet_rows=len(data), decoded_samples=len(indices),
                  min_steps=int(lengths.min()), max_steps=int(lengths.max()),
                  keys=list(sample), image_shape=list(image.shape), action_shape=list(sample["action"].shape))
    if name == "test_5":
        result["lengths"] = lengths.tolist()
    print(json.dumps(result), flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    for dataset_name in sys.argv[1:] or EXPECTED:
        verify(dataset_name)
