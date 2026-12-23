"""Показать пары «кадр до шага — действие» из эпизода Practice_3."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        obs, actions = data["obs"], data["actions"]
        dones, success = data["dones"], data["success"]
    if obs.ndim != 4 or obs.shape[1:] != (84, 84, 3) or obs.dtype != np.uint8:
        raise ValueError("Ожидались RGB-кадры uint8 формы (T, 84, 84, 3)")
    n = len(obs)
    if not n or actions.shape != (n, 8) or not np.isfinite(actions).all():
        raise ValueError("На каждый кадр нужно восемь конечных значений действия")
    if dones.shape != (n,) or np.any(dones[:-1]) or dones[-1] != 1:
        raise ValueError("Только последний шаг должен иметь done = 1")
    if success.shape != () or success.item() not in (0, 1):
        raise ValueError("success должен быть скаляром 0 или 1")
    print(f"obs.shape = {obs.shape}, {obs.dtype}")
    print(f"actions.shape = {actions.shape}, {actions.dtype}")
    print(f"dones.shape = {dones.shape}, dones[-1] = {dones[-1]}, success = {success.item()}")
    return obs, actions, int(success.item())


def select_steps(actions):
    """Включить момент закрытия пальцев, даже если эпизод короткий."""
    last = len(actions) - 1
    closing = np.flatnonzero((actions[:-1, 7] >= 0) & (actions[1:, 7] < 0))
    if closing.size:
        t = int(closing[0]) + 1
        return sorted({0, t // 2, t - 1, t, (t + last) // 2, last})
    return np.linspace(0, last, min(6, last + 1), dtype=int).tolist()


def visualize(path, output, steps=None):
    obs, actions, success = load_episode(path)
    steps = steps or select_steps(actions)
    if any(t < 0 or t >= len(obs) for t in steps):
        raise ValueError(f"Допустимые номера шагов от 0 до {len(obs) - 1}")

    fig, axes = plt.subplots(1, len(steps), figsize=(3.25 * len(steps), 4.65),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{path.parent.name} / {path.name}    ·    "
                 f"{len(obs)} шагов    ·    success = {success}",
                 fontsize=15, color="#18334c", weight="bold")
    for ax, t in zip(axes[0], steps):
        action = actions[t]
        print(f"Шаг {t:3d}  {action.tolist()}")
        ax.imshow(obs[t], interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"Шаг {t}   ·   {t * 0.05:.2f} с", fontsize=12, color="#18334c")
        # Две строки по четыре компоненты. Восьмая управляет пальцами.
        values = [f"{x:+.3f}" for x in action]
        ax.set_xlabel("[" + " ".join(values[:4]) + "\n " + " ".join(values[4:]) + "]",
                      fontfamily="monospace", fontsize=10, labelpad=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Сохранено в {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", nargs="?", type=Path,
                        default=Path("dataset/demo/episode_0000.npz"))
    parser.add_argument("--steps", type=int, nargs="+", help="Номера кадров с нуля")
    parser.add_argument("--output", type=Path, default=Path("episode_frames.png"))
    args = parser.parse_args()
    visualize(args.episode, args.output, args.steps)
