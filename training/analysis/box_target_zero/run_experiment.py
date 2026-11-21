"""Preregister, train one reward ablation, restore source, and evaluate it."""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUN = ROOT / "logs/box_target_zero"
TRAIN = ROOT / "train.py"
HYPOTHESIS = OUT / "hypothesis.md"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def stage(value):
    state = dict(stage=value, timestamp=now())
    write("progress.json", state)
    print(json.dumps(state), flush=True)


def run(args, logfile):
    with logfile.open("w", encoding="utf-8") as stream:
        subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    assert not RUN.exists(), "Refusing to overwrite an existing run"
    assert not (OUT / "preregistration.json").exists(), "Already preregistered"
    original = TRAIN.read_bytes()
    assert b"env_cfg.reward_config.scales." not in original
    prereg = dict(registered_at=now(), hypothesis_sha256=sha(HYPOTHESIS.read_bytes()),
                  original_train_sha256=sha(original), experiment="box_target_zero",
                  mean_reward_upper_bound=1098.77451171875, successes_upper_bound=3,
                  train_command=["python3", "-u", "train.py", "--exp_name", "box_target_zero"])
    write("preregistration.json", prereg)
    stage("preregistered")
    RUN.mkdir()
    (OUT / "train_original.py").write_bytes(original)
    anchor = b"    raw_env = registry.load(ENV_NAME, config=env_cfg)"
    assert original.count(anchor) == 1
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    modified = original.replace(anchor, b"    env_cfg.reward_config.scales.box_target = 0.0" + newline + anchor)
    (RUN / "train_snapshot.py").write_bytes(modified)
    metadata = dict(prereg, change="env_cfg.reward_config.scales.box_target = 0.0",
                    modified_train_sha256=sha(modified), num_envs=4096, max_iters=1001,
                    training_seed=1, evaluation_seed=42, inference_reward_config="default")
    (RUN / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    capture = (
        "import json; from mujoco_playground import registry; "
        "c=registry.get_default_config('PandaPickCube'); "
        "open('reports/box_target_zero/default_env_config.json','w').write(json.dumps(c.to_dict(),indent=2)); "
        "c.reward_config.scales.box_target=0.0; "
        "open('logs/box_target_zero/env_config.json','w').write(json.dumps(c.to_dict(),indent=2))"
    )
    run([sys.executable, "-c", capture], RUN / "config_capture.log")
    assert TRAIN.read_bytes() == original
    assert sha(HYPOTHESIS.read_bytes()) == prereg["hypothesis_sha256"]
    TRAIN.write_bytes(modified)
    try:
        metadata["training_started_at"] = now()
        (RUN / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage("training")
        run([sys.executable, "-u", "train.py", "--exp_name", "box_target_zero"], RUN / "training.log")
    finally:
        if TRAIN.read_bytes() == modified:
            TRAIN.write_bytes(original)
        else:
            raise RuntimeError("External edit to train.py; original preserved in report")
    checkpoint = max(RUN.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    assert checkpoint.name == "model_1000.pt"
    metadata.update(training_completed_at=now(), checkpoint=checkpoint.name,
                    checkpoint_sha256=sha(checkpoint.read_bytes()))
    command = [sys.executable, "-u", "inference.py", "--checkpoint",
               str(checkpoint.relative_to(ROOT)), "--episodes", "10", "--record",
               str((RUN / "inference_10.mp4").relative_to(ROOT))]
    metadata["inference_command"] = command
    (RUN / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stage("inference")
    run(command, RUN / "inference_10.log")
    assert TRAIN.read_bytes() == original
    assert sha(HYPOTHESIS.read_bytes()) == prereg["hypothesis_sha256"]
    stage("complete")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        write("progress.json", dict(stage="failed", error=str(exc), timestamp=now()))
        raise
