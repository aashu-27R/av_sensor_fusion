import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from scenario import build_edge_case_scenarios
from run_simulation import run_scenario

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def plot_scenario(name, gt, est, t, result):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    fig.suptitle(f"{name}  —  {'PASS' if result['pass'] else 'FAIL'}  "
                 f"(pos RMSE={result['position_rmse_m']}m, vel RMSE={result['velocity_rmse_mps']}m/s, "
                 f"track drops={result['track_drops']})", fontsize=11)

    ax = axes[0]
    ax.plot(gt[:, 0], gt[:, 1], "k-", lw=2, label="ground truth")
    ax.plot(est[:, 0], est[:, 1], "r--", lw=1.3, label="fused estimate")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("Trajectory (top-down)")
    ax.legend(fontsize=8); ax.axis("equal")

    ax = axes[1]
    pos_err = np.hypot(est[:, 0] - gt[:, 0], est[:, 1] - gt[:, 1])
    ax.plot(t, pos_err, color="tab:blue")
    ax.axhline(result["thresholds"]["position_rmse_m"], color="gray", ls=":", label="RMSE threshold")
    ax.set_xlabel("time (s)"); ax.set_ylabel("position error (m)"); ax.set_title("Position error over time")
    ax.legend(fontsize=8)

    ax = axes[2]
    vel_err = np.hypot(est[:, 2] - gt[:, 2], est[:, 3] - gt[:, 3])
    ax.plot(t, vel_err, color="tab:orange")
    ax.axhline(result["thresholds"]["velocity_rmse_mps"], color="gray", ls=":", label="RMSE threshold")
    ax.set_xlabel("time (s)"); ax.set_ylabel("velocity error (m/s)"); ax.set_title("Velocity error over time")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"{name}.png")
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main():
    scenarios, t_grid = build_edge_case_scenarios()
    for name, agents in scenarios.items():
        result, gt, est, t = run_scenario(name, agents, t_grid)
        path = plot_scenario(name, gt, est, t, result)
        print("wrote", path)


if __name__ == "__main__":
    main()
