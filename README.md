# Multi-Sensor Fusion Tracker with Automated Scenario Regression Testing

A camera+radar sensor-fusion tracking system (Extended Kalman Filter) evaluated
against a curated set of AV perception edge cases — occlusion, sensor dropout,
and sudden braking — with an automated pass/fail regression suite, similar in
shape to what an AV simulation platform (e.g. Applied Intuition) runs against
a perception stack, or what a self-driving company's CI runs on every commit.

## What it does

- Simulates ground-truth agent trajectories (vehicles, pedestrians) under a
  constant-velocity motion model, with scripted edge-case events: occlusion
  windows, per-sensor dropout windows, and sudden speed changes.
- Simulates two noisy sensors with realistic, *different* error
  characteristics: a camera (bearing + range, no velocity, noise grows with
  distance) and a radar (range + bearing + range-rate, coarser spatially but
  gives direct velocity).
- Fuses both into a single track per object using an Extended Kalman Filter
  (nonlinear observation models for both sensors) with gated
  nearest-neighbor data association across multiple simultaneous tracks.
- Runs 4 scenarios through the full pipeline and scores each against
  position-RMSE, velocity-RMSE, and track-continuity thresholds — an
  automated regression suite, not just a demo.

**Result: 3/4 scenarios pass.** The one that doesn't is a real, understood
limitation (see below) rather than a bug — and that's arguably the more
interesting result the project surfaces.

## Bugs found and fixed while building this

The first full run of the regression suite was 2/4 passing, with the failures
initially looking like a fusion-accuracy problem. Debugging surfaced two
distinct real issues, neither of which was where the error first appeared to be:

**1. Spurious track fragmentation from routine sensor noise.**
A single camera measurement that failed its statistical gate (expected to
happen ~1% of the time by chance) caused the tracker to immediately spawn a
duplicate track rather than tolerate the miss — fragmenting an
already-healthy, well-established track and inflating the "track drop"
count. Fixed with track-initiation debouncing: a new track only spawns if no
existing track is nearby in raw Euclidean distance, even if that existing
track's statistical gate rejected the measurement.

**2. Velocity RMSE dominated by a track-initialization transient, not steady-state error.**
Tracing where in time the velocity error actually occurred (rather than
trusting the aggregate RMSE number) showed the error was concentrated almost
entirely in the first ~0.5s of a track's life, when a new track starts with
velocity assumed to be zero and needs several update cycles to converge.
Fixed by seeding a new track's initial velocity from radar's direct
range-rate measurement when available, instead of zero — cutting the
`radar_dropout_lead_vehicle` scenario's velocity RMSE from 2.19 m/s to
0.40 m/s. This also surfaced a second, easy-to-miss bug: the fix initially had
*zero effect* because camera measurements were processed before radar at each
timestep, so camera always won the race to spawn (and badly initialize) the
track before radar's better information arrived. Reordering sensor
processing (radar before camera) was required for the velocity-seeding fix
to actually take effect.

## The one scenario that still fails, and why that's a legitimate finding

`sudden_braking_lead_vehicle` fails on velocity RMSE (1.93 m/s vs. a 1.2 m/s
threshold). Plotting the error over time (see `outputs/*.png`) shows why:
error is ~10x higher during the 2-second braking window than outside it, and
spikes sharply in the instant right after the scripted deceleration, then
recovers within ~0.4s. This is the textbook limitation of a
constant-velocity motion model in a Kalman filter: it assumes no
acceleration between updates, so a genuine sudden deceleration is
inherently something this filter design will lag behind. Production AV
trackers handle this with an Interacting Multiple Model (IMM) filter that
blends a constant-velocity and constant-acceleration model based on which
better explains recent residuals — a natural, scoped next step rather than
a fix I bolted on to force a pass.

## Repo layout

```
src/
  scenario.py         ground-truth trajectory + edge-case scenario generator
  sensors.py          camera and radar noise models
  tracker.py          EKF track + multi-object gated association/tracker
  run_simulation.py   runs all scenarios, computes metrics, pass/fail
  make_plots.py       trajectory + error plots per scenario
outputs/
  regression_results.json         machine-readable pass/fail results
  <scenario_name>.png             trajectory + position/velocity error plots
```

## Run it

```
python3 src/run_simulation.py   # prints pass/fail table, writes results JSON
python3 src/make_plots.py       # writes per-scenario plots to outputs/
```

## Known limitations (scoped out, not hidden)

- Data association is nearest-neighbor with a chi-square gate, sufficient
  for the single/few-object scenarios here. A denser scene would need JPDA
  or a Hungarian-algorithm assignment to handle ambiguous multi-object
  associations correctly.
- Motion model is constant-velocity only; see the braking-scenario
  discussion above for what that costs and the standard fix (IMM).
- Ego vehicle motion is not modeled (static reference frame) — a real stack
  needs to compensate for ego motion/odometry when converting
  sensor-relative detections to a world frame.
