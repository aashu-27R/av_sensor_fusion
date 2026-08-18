"""
Runs each edge-case scenario through simulated sensors -> EKF fusion tracker,
computes tracking-accuracy metrics against ground truth, and reports a
pass/fail regression result per scenario -- the same shape of output an AV
simulation platform's automated test suite would produce.
"""
import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from scenario import build_edge_case_scenarios, simulate_agent_trajectory, is_occluded, is_dropped
from sensors import camera_measurement, radar_measurement
from tracker import MultiObjectTracker

CAMERA_HZ_DIVISOR = 1   # every step
RADAR_HZ_DIVISOR = 2    # radar runs at half the rate of camera (realistic)

# Pass/fail thresholds for the automated regression suite
POSITION_RMSE_THRESHOLD_M = 1.5
VELOCITY_RMSE_THRESHOLD_MPS = 1.2
MAX_ALLOWED_TRACK_DROPS = 1   # a "track drop" = tracker loses & re-IDs the object


def polar_to_xy(rng, bearing):
    return rng * np.cos(bearing), rng * np.sin(bearing)


def run_scenario(name, agents, t_grid):
    tracked_agent = agents[0]  # the pedestrian/vehicle of interest; agents[1] is ego (untracked reference)
    gt = simulate_agent_trajectory(tracked_agent, t_grid)

    tracker = MultiObjectTracker()
    est_history = []
    matched_track_id_over_time = []
    dt = t_grid[1] - t_grid[0]

    for i, t in enumerate(t_grid):
        tracker.predict_all(dt)

        measurements = []
        occluded = is_occluded(tracked_agent, t)
        cam_dropped = is_dropped(tracked_agent, "camera", t) or occluded
        radar_dropped = is_dropped(tracked_agent, "radar", t) or occluded

        true_x, true_y, true_vx, true_vy = gt[i]

        # Process radar before camera when both are available at the same
        # timestep: radar can seed a new track's velocity directly from
        # range-rate, whereas camera cannot observe velocity at all. If
        # camera ran first it would always win the race to spawn a new
        # track (with velocity assumed zero), and radar's more informative
        # measurement would arrive "too late" to help initialize that track.
        if not radar_dropped and i % RADAR_HZ_DIVISOR == 0:
            z, R = radar_measurement(true_x, true_y, true_vx, true_vy)
            xy_guess = polar_to_xy(z[0], z[1])
            tracker.associate_and_update([(z, R, xy_guess)], sensor="radar")

        if not cam_dropped and i % CAMERA_HZ_DIVISOR == 0:
            z, R = camera_measurement(true_x, true_y)
            xy_guess = polar_to_xy(z[0], z[1])
            tracker.associate_and_update([(z, R, xy_guess)], sensor="camera")

        if tracker.tracks:
            # nearest track to ground truth = "the" track for this single-object scenario
            best_tid = min(
                tracker.tracks,
                key=lambda tid: np.hypot(tracker.tracks[tid].x[0] - true_x,
                                          tracker.tracks[tid].x[1] - true_y)
            )
            est_history.append(tracker.tracks[best_tid].x.copy())
            matched_track_id_over_time.append(best_tid)
        else:
            est_history.append(np.array([np.nan] * 4))
            matched_track_id_over_time.append(None)

    est_history = np.array(est_history)

    # Track drops = number of times the "active" track ID changes (re-ID event)
    ids = [x for x in matched_track_id_over_time if x is not None]
    track_drops = sum(1 for a, b in zip(ids, ids[1:]) if a != b)

    valid = ~np.isnan(est_history[:, 0])
    pos_err = np.hypot(est_history[valid, 0] - gt[valid, 0], est_history[valid, 1] - gt[valid, 1])
    vel_err = np.hypot(est_history[valid, 2] - gt[valid, 2], est_history[valid, 3] - gt[valid, 3])

    pos_rmse = float(np.sqrt(np.mean(pos_err ** 2))) if len(pos_err) else float("nan")
    vel_rmse = float(np.sqrt(np.mean(vel_err ** 2))) if len(vel_err) else float("nan")
    coverage = float(valid.mean())

    passed = (
        pos_rmse <= POSITION_RMSE_THRESHOLD_M
        and vel_rmse <= VELOCITY_RMSE_THRESHOLD_MPS
        and track_drops <= MAX_ALLOWED_TRACK_DROPS
    )

    return {
        "scenario": name,
        "position_rmse_m": round(pos_rmse, 3),
        "velocity_rmse_mps": round(vel_rmse, 3),
        "track_continuity_coverage": round(coverage, 3),
        "track_drops": track_drops,
        "pass": bool(passed),
        "thresholds": {
            "position_rmse_m": POSITION_RMSE_THRESHOLD_M,
            "velocity_rmse_mps": VELOCITY_RMSE_THRESHOLD_MPS,
            "max_track_drops": MAX_ALLOWED_TRACK_DROPS,
        },
    }, gt, est_history, t_grid


def main():
    scenarios, t_grid = build_edge_case_scenarios()
    results = []
    all_runs = {}
    for name, agents in scenarios.items():
        result, gt, est, t = run_scenario(name, agents, t_grid)
        results.append(result)
        all_runs[name] = {"gt": gt, "est": est, "t": t}
        status = "PASS" if result["pass"] else "FAIL"
        print(f"[{status}] {name:38s} pos_rmse={result['position_rmse_m']:.2f}m  "
              f"vel_rmse={result['velocity_rmse_mps']:.2f}m/s  "
              f"coverage={result['track_continuity_coverage']:.0%}  "
              f"track_drops={result['track_drops']}")

    n_pass = sum(r["pass"] for r in results)
    print(f"\n{n_pass}/{len(results)} scenarios passed regression thresholds")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "regression_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results, all_runs


if __name__ == "__main__":
    main()
