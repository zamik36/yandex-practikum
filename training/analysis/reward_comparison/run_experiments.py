"""Run the two reward experiments sequentially and preserve their source.

From the project container: python3 -u reports/reward_comparison/run_experiments.py
Existing experiment directories are never overwritten.
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / "train.py"
EXPERIMENTS = [("box_target_strong", "box_target", 40.0),
               ("qpos_strong", "robot_target_qpos", 30.0)]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def progress(stage, **extra):
    state = dict(stage=stage, timestamp=stamp(), **extra)
    (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state), flush=True)


def run(command, logfile):
    with logfile.open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def main():
    for name, _, _ in EXPERIMENTS:
        if (ROOT / "logs" / name).exists():
            raise RuntimeError(f"Experiment already exists: {name}")
    original = TRAIN.read_bytes()
    (OUT / "train_original.py").write_bytes(original)
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    anchor = b"    raw_env = registry.load(ENV_NAME, config=env_cfg)"
    assert original.count(anchor) == 1
    assert b"env_cfg.reward_config.scales." not in original
    for name, key, value in EXPERIMENTS:
        directory = ROOT / "logs" / name
        directory.mkdir()
        code = f"env_cfg.reward_config.scales.{key} = {value}"
        modified = original.replace(anchor, b"    " + code.encode() + newline + anchor)
        metadata = dict(experiment=name, change=code, created_at=stamp(),
                        train_command=["python3", "-u", "train.py", "--exp_name", name],
                        num_envs=4096, max_iters=1001, seed=1,
                        original_train_sha256=hashlib.sha256(original).hexdigest(),
                        modified_train_sha256=hashlib.sha256(modified).hexdigest(),
                        inference_reward_config="default (common independent evaluation)")
        (directory / "train_snapshot.py").write_bytes(modified)
        (directory / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        # Read actual library defaults in a separate process so its JAX context
        # is released before training starts.
        capture = (
            "import json; from mujoco_playground import registry; "
            "c=registry.get_default_config('PandaPickCube'); "
            f"c.reward_config.scales.{key}={value}; "
            f"open('logs/{name}/env_config.json','w').write(json.dumps(c.to_dict(),indent=2))"
        )
        run([sys.executable, "-c", capture], directory / "config_capture.log")
        if TRAIN.read_bytes() != original:
            raise RuntimeError("train.py changed externally; refusing to replace it")
        TRAIN.write_bytes(modified)
        try:
            progress("training", experiment=name, change=code)
            run([sys.executable, "-u", "train.py", "--exp_name", name],
                directory / "training.log")
        finally:
            if TRAIN.read_bytes() == modified:
                TRAIN.write_bytes(original)
            else:
                raise RuntimeError("train.py changed externally; original saved in report")
        checkpoint = max(directory.glob("model_*.pt"),
                         key=lambda p: int(p.stem.split("_")[-1]))
        assert checkpoint.name == "model_1000.pt", checkpoint
        command = [sys.executable, "-u", "inference.py", "--checkpoint",
                   str(checkpoint.relative_to(ROOT)), "--episodes", "10", "--record",
                   str((directory / "inference_10.mp4").relative_to(ROOT))]
        metadata.update(inference_command=command, checkpoint=checkpoint.name,
                        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        (directory / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        progress("inference", experiment=name, checkpoint=checkpoint.name)
        run(command, directory / "inference_10.log")
        progress("experiment_complete", experiment=name)
    assert TRAIN.read_bytes() == original
    progress("all_complete")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        progress("failed", error=str(exc))
        raise
