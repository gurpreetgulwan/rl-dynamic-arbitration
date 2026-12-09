from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_preset(preset_name: str) -> None:
  root = Path(__file__).resolve().parent.parent
  npz_path = root / "results" / f"{preset_name}_results.npz"
  fig_dir = root / "analysis" / "figures"
  fig_dir.mkdir(parents=True, exist_ok=True)

  with np.load(npz_path) as data:
    episodes = data["episodes"]
    mb_ret = data["mb_mean_ret"]
    mf_ret = data["mf_mean_ret"]
    mb_steps = data["mb_mean_steps"]
    mf_steps = data["mf_mean_steps"]

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

  ax1.plot(episodes, mb_ret, label="ModelBased")
  ax1.plot(episodes, mf_ret, label="Qlearning")
  ax1.axhline(0.9, linestyle="--", linewidth=1, label="0.9 target")
  ax1.set_title(f"{preset_name}: Mean Undiscounted Return")
  ax1.set_xlabel("Episode")
  ax1.set_ylabel("Return")
  ax1.set_ylim(-1.05, 1.05)
  ax1.legend()

  ax2.plot(episodes, mb_steps, label="ModelBased")
  ax2.plot(episodes, mf_steps, label="Qlearning")
  ax2.set_title(f"{preset_name}: Mean Steps per Episode")
  ax2.set_xlabel("Episode")
  ax2.set_ylabel("Steps")
  ax2.legend()

  fig.tight_layout()
  fig.savefig(fig_dir / f"{preset_name}_summary.png", dpi=150)
  plt.close(fig)


if __name__ == "__main__":
  plot_preset("stationary_slip")
