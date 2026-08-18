"""
Extended Kalman Filter (EKF) based multi-sensor fusion tracker.

State: [x, y, vx, vy] (constant-velocity process model between updates).
Camera gives (range, bearing) -- nonlinear observation of [x, y].
Radar gives (range, bearing, range-rate) -- nonlinear observation of the
full state, and is the only source of *direct* velocity information.

This mirrors the classic argument for sensor fusion in AV perception
stacks: camera alone can't observe velocity without differentiating noisy
position estimates (laggy, noisy); radar alone has poor bearing resolution
and can't see pedestrians well; fusing both gives a track that is both
angularly precise and velocity-aware.
"""
import numpy as np


class EKFTrack:
    def __init__(self, track_id, x0, y0, vx0=0.0, vy0=0.0):
        self.track_id = track_id
        self.x = np.array([x0, y0, vx0, vy0], dtype=float)
        self.P = np.diag([4.0, 4.0, 9.0, 9.0])   # initial uncertainty
        self.age = 0
        self.misses = 0          # consecutive updates with no matched measurement
        self.history = []        # for RMSE / plotting

    def predict(self, dt, q_std=1.5):
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]])
        # Process noise: models unmodeled acceleration (turns, braking)
        q = q_std ** 2
        Q = q * np.array([
            [dt**4/4, 0, dt**3/2, 0],
            [0, dt**4/4, 0, dt**3/2],
            [dt**3/2, 0, dt**2, 0],
            [0, dt**3/2, 0, dt**2],
        ])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def _camera_h(self):
        x, y, vx, vy = self.x
        r = np.hypot(x, y)
        r = max(r, 1e-3)
        bearing = np.arctan2(y, x)
        h = np.array([r, bearing])
        H = np.array([
            [x / r, y / r, 0, 0],
            [-y / r**2, x / r**2, 0, 0],
        ])
        return h, H

    def _radar_h(self):
        x, y, vx, vy = self.x
        r = np.hypot(x, y)
        r = max(r, 1e-3)
        bearing = np.arctan2(y, x)
        range_rate = (x * vx + y * vy) / r
        h = np.array([r, bearing, range_rate])
        H = np.array([
            [x / r, y / r, 0, 0],
            [-y / r**2, x / r**2, 0, 0],
            [vx/r - x*(x*vx + y*vy)/r**3, vy/r - y*(x*vx + y*vy)/r**3, x/r, y/r],
        ])
        return h, H

    def update(self, z, R, sensor):
        h, H = self._camera_h() if sensor == "camera" else self._radar_h()
        y_resid = z - h
        y_resid[1] = (y_resid[1] + np.pi) % (2 * np.pi) - np.pi  # wrap bearing
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_resid
        self.P = (np.eye(4) - K @ H) @ self.P
        self.misses = 0

    def mahalanobis_gate(self, z, R, sensor, gate_threshold=9.21):
        """Chi-square gate (2 or 3 DOF) for data association -- rejects a
        measurement as not belonging to this track if it's statistically
        too far from the predicted state."""
        h, H = self._camera_h() if sensor == "camera" else self._radar_h()
        y_resid = z - h
        y_resid[1] = (y_resid[1] + np.pi) % (2 * np.pi) - np.pi
        S = H @ self.P @ H.T + R
        d2 = y_resid.T @ np.linalg.inv(S) @ y_resid
        return d2, d2 < gate_threshold


class MultiObjectTracker:
    """Nearest-neighbor (gated) data association across a small number of
    simultaneous tracks. Sufficient for the scenario counts here; a
    production stack would use JPDA or a Hungarian assignment, noted in
    the README as a scaling limitation."""

    def __init__(self):
        self.tracks = {}
        self._next_id = 0

    def _new_track(self, z_xy, v0=(0.0, 0.0)):
        tid = f"track_{self._next_id}"
        self._next_id += 1
        self.tracks[tid] = EKFTrack(tid, z_xy[0], z_xy[1], vx0=v0[0], vy0=v0[1])
        return tid

    def predict_all(self, dt):
        for tr in self.tracks.values():
            tr.predict(dt)

    def associate_and_update(self, measurements, sensor, max_misses=8):
        """measurements: list of (z, R, approx_xy_for_bootstrap).
        Nearest-neighbor gated association: each track claims its closest
        statistically-valid measurement; unclaimed measurements spawn new
        tracks; tracks that go unmatched too many cycles in a row (e.g.
        during an occlusion or dropout window) are pruned."""
        unmatched = list(range(len(measurements)))
        matched_track_ids = set()

        for tid, tr in self.tracks.items():
            best_j, best_d2 = None, None
            for j in unmatched:
                z, R, _ = measurements[j]
                d2, ok = tr.mahalanobis_gate(z, R, sensor)
                if ok and (best_d2 is None or d2 < best_d2):
                    best_j, best_d2 = j, d2
            if best_j is not None:
                z, R, _ = measurements[best_j]
                tr.update(z, R, sensor)  # sets tr.misses = 0 internally
                matched_track_ids.add(tid)
                unmatched.remove(best_j)

        # Only unmatched tracks accumulate a miss this cycle
        for tid, tr in self.tracks.items():
            if tid not in matched_track_ids:
                tr.misses += 1

        # Only spawn a new track if the unmatched measurement isn't just a
        # single noisy miss against an already-established track. Without
        # this check, one bad-luck measurement that fails the tight
        # statistical gate (expected ~1% of the time by chance) spawns a
        # duplicate track, fragmenting an otherwise healthy track and
        # inflating the track-drop count -- a track-initiation debounce
        # against raw Euclidean distance (looser than the statistical gate)
        # avoids this while still letting genuinely new objects spawn tracks.
        SPAWN_SUPPRESSION_RADIUS_M = 5.0
        for j in unmatched:
            z, R, xy_guess = measurements[j]
            if xy_guess is None:
                continue
            near_existing = any(
                np.hypot(tr.x[0] - xy_guess[0], tr.x[1] - xy_guess[1]) < SPAWN_SUPPRESSION_RADIUS_M
                for tr in self.tracks.values()
            )
            if not near_existing:
                # Seed initial velocity from radar's direct range-rate
                # measurement when available -- this is the whole point of
                # fusing radar in: a lone position fix can't reveal
                # velocity, but range-rate can, which removes the ~0.5s
                # "cold start" convergence lag a camera-only track exhibits.
                v0 = (0.0, 0.0)
                if sensor == "radar" and len(z) == 3:
                    rng, bearing, range_rate = z
                    v0 = (range_rate * np.cos(bearing), range_rate * np.sin(bearing))
                self._new_track(xy_guess, v0=v0)

        dead = [tid for tid, tr in self.tracks.items() if tr.misses > max_misses]
        for tid in dead:
            del self.tracks[tid]
