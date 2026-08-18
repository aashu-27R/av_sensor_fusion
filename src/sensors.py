"""
Simulated sensor models.

Camera: bearing + range, higher angular precision, no velocity info, higher
        noise at range (pixel-to-meters error grows with distance).
Radar:  range + range-rate, lower angular precision but direct velocity
        (Doppler) measurement, this is why sensor fusion beats either alone.
"""
import numpy as np

RNG = np.random.default_rng(42)


def camera_measurement(true_x, true_y, ego_x=0.0, ego_y=0.0):
    dx, dy = true_x - ego_x, true_y - ego_y
    true_range = np.hypot(dx, dy)
    true_bearing = np.arctan2(dy, dx)

    bearing_noise_std = 0.01                       # ~0.6 deg
    range_noise_std = 0.02 * true_range + 0.15      # grows with distance

    z_bearing = true_bearing + RNG.normal(0, bearing_noise_std)
    z_range = true_range + RNG.normal(0, range_noise_std)
    return np.array([z_range, z_bearing]), np.diag([range_noise_std**2, bearing_noise_std**2])


def radar_measurement(true_x, true_y, true_vx, true_vy, ego_x=0.0, ego_y=0.0):
    dx, dy = true_x - ego_x, true_y - ego_y
    true_range = np.hypot(dx, dy)
    true_bearing = np.arctan2(dy, dx)
    los = np.array([np.cos(true_bearing), np.sin(true_bearing)])
    true_range_rate = np.dot([true_vx, true_vy], los)

    range_noise_std = 0.10          # radar is coarser spatially...
    range_rate_noise_std = 0.05     # ...but very precise on radial velocity
    bearing_noise_std = 0.02

    z_range = true_range + RNG.normal(0, range_noise_std)
    z_bearing = true_bearing + RNG.normal(0, bearing_noise_std)
    z_rr = true_range_rate + RNG.normal(0, range_rate_noise_std)
    return (np.array([z_range, z_bearing, z_rr]),
            np.diag([range_noise_std**2, bearing_noise_std**2, range_rate_noise_std**2]))
