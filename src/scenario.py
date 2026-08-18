"""
Synthetic driving scenario generator.

Generates ground-truth trajectories for multiple road agents (vehicles,
pedestrians) under a constant-turn-rate-and-velocity (CTRV) motion model,
plus scripted "edge case" events: occlusion windows and sensor dropout
windows, similar to the kind of scenario libraries AV simulation platforms
(e.g. Applied Intuition) use for regression testing a perception stack.
"""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Agent:
    agent_id: str
    kind: str  # "vehicle" | "pedestrian"
    x0: float
    y0: float
    speed: float          # m/s, constant unless specified
    heading0: float       # radians
    turn_rate: float = 0.0  # rad/s (0 = straight line)
    occluded_windows: list = field(default_factory=list)   # [(t_start, t_end), ...]
    dropout_windows: dict = field(default_factory=dict)    # {"camera": [(t0,t1)], "radar": [...]}
    speed_profile: list = field(default_factory=list)      # [(t, new_speed), ...] for braking events


def simulate_agent_trajectory(agent: Agent, t_grid: np.ndarray) -> np.ndarray:
    """Returns ground-truth [x, y, vx, vy] for each timestep under CTRV,
    applying any scripted speed changes (e.g. sudden braking)."""
    n = len(t_grid)
    state = np.zeros((n, 4))
    x, y, heading, speed = agent.x0, agent.y0, agent.heading0, agent.speed
    dt = t_grid[1] - t_grid[0] if n > 1 else 0.1

    speed_events = sorted(agent.speed_profile, key=lambda e: e[0])
    event_idx = 0

    for i, t in enumerate(t_grid):
        while event_idx < len(speed_events) and t >= speed_events[event_idx][0]:
            speed = speed_events[event_idx][1]
            event_idx += 1
        vx = speed * np.cos(heading)
        vy = speed * np.sin(heading)
        state[i] = [x, y, vx, vy]
        x += vx * dt
        y += vy * dt
        heading += agent.turn_rate * dt
    return state


def is_occluded(agent: Agent, t: float) -> bool:
    return any(t0 <= t <= t1 for (t0, t1) in agent.occluded_windows)


def is_dropped(agent: Agent, sensor: str, t: float) -> bool:
    for (t0, t1) in agent.dropout_windows.get(sensor, []):
        if t0 <= t <= t1:
            return True
    return False


def build_edge_case_scenarios(duration=12.0, dt=0.1):
    """Returns a dict of named scenarios, each a list[Agent], mirroring the
    kind of curated regression scenarios an AV sim platform would ship:
    occluded pedestrian crossing, radar dropout on a lead vehicle, and a
    sudden-braking lead vehicle."""
    scenarios = {}

    # Scenario 1: pedestrian occluded by a parked vehicle for 2s mid-crossing
    ped = Agent(
        agent_id="ped_0", kind="pedestrian",
        x0=15.0, y0=-8.0, speed=1.4, heading0=np.pi / 2,
        occluded_windows=[(3.0, 5.0)],
    )
    ego_ref = Agent(agent_id="ego", kind="vehicle", x0=0.0, y0=0.0, speed=8.0, heading0=0.0)
    scenarios["occluded_pedestrian_crossing"] = [ped, ego_ref]

    # Scenario 2: lead vehicle drops out of radar (multipath / weather) for 1.5s
    lead = Agent(
        agent_id="lead_0", kind="vehicle",
        x0=30.0, y0=0.0, speed=12.0, heading0=0.0,
        dropout_windows={"radar": [(4.0, 5.5)]},
    )
    scenarios["radar_dropout_lead_vehicle"] = [lead, ego_ref]

    # Scenario 3: lead vehicle brakes hard (12 m/s -> 2 m/s in ~1.5s)
    braking_lead = Agent(
        agent_id="lead_1", kind="vehicle",
        x0=25.0, y0=0.0, speed=12.0, heading0=0.0,
        speed_profile=[(4.0, 2.0)],
    )
    scenarios["sudden_braking_lead_vehicle"] = [braking_lead, ego_ref]

    # Scenario 4: combined stress case - occlusion + camera dropout overlapping
    ped2 = Agent(
        agent_id="ped_1", kind="pedestrian",
        x0=20.0, y0=-6.0, speed=1.6, heading0=np.pi / 2,
        occluded_windows=[(2.0, 3.5)],
        dropout_windows={"camera": [(3.0, 4.0)]},
    )
    scenarios["compound_occlusion_and_dropout"] = [ped2, ego_ref]

    return scenarios, np.arange(0, duration, dt)
