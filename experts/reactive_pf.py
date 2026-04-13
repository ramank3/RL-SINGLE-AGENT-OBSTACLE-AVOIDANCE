"""Reactive potential-field expert.

Sensor-explainable by construction: reads only `obs` (denormalized into goal
vector + lidar ranges), never the ground-truth obstacle list. This ensures
the BC student, which also only sees `obs`, isn't trained to mimic decisions
that would require information its inputs don't carry.

See: /home/rk32226/.claude/plans/compiled-juggling-yeti.md for the design doc.
"""
import numpy as np

from drone_env.env import V_MAX, MAX_RANGE, LIDAR_ANGLES
from drone_env.world import ARENA_W, ARENA_H


# Force scales.
K_ATT = V_MAX          # 1.0 — attractive force = unit goal vector × V_MAX.
K_REP = 1.0            # Repulsive scale. Empirically tuned.
K_TAN = 1.5            # Tangent term. Slightly bumped to push harder around obstacles.

# No drone-radius shift — tried r_eff = r - DRONE_RADIUS and it over-repelled
# at close range, causing timeouts in narrow-clearance cases.
DRONE_RADIUS = 0.0

# Tangent activates when any beam drops below TAN_TRIGGER_FRAC * MAX_RANGE,
# front-loading the routing response before late-deflection twitchiness.
TAN_TRIGGER_FRAC = 0.7

# Avoid 1/0 if a beam reads ~= 0 (shouldn't happen with drone_radius clearance,
# but defensive).
RANGE_FLOOR = 1e-3

# LIDAR_ANGLES = [0, π/2, π, 3π/2] → beams point [east, north, west, south].
BEAM_DIRS = np.array(
    [[np.cos(a), np.sin(a)] for a in LIDAR_ANGLES],
    dtype=np.float64,
)

# Obs denormalization constants (derived from observation_space layout in env.py).
_OBS_GOAL_SCALE = np.array([2.0 * ARENA_W, 2.0 * ARENA_H], dtype=np.float64)


class ReactivePF:
    name = "reactive_pf"

    # Deliberately does NOT accept `world`. Using world.obstacles would break
    # the sensor-explainability criterion — all obstacle info must come from
    # the lidar segment of `obs`. Do not add a world reference.
    def __init__(self, world=None):
        pass

    def reset(self, obs, info):
        pass

    def act(self, obs, info):
        # Expert reads ONLY `obs`. The `info` arg stays for protocol consistency.
        # obs layout (8-dim):
        #   [0:2] = [dx/(2W), dy/(2H)]   dx,dy = goal - pos
        #   [2:4] = [vx/V_MAX, vy/V_MAX]
        #   [4:8] = lidar_0..3 / MAX_RANGE
        obs = np.asarray(obs, dtype=np.float64)
        goal_rel = obs[0:2] * _OBS_GOAL_SCALE
        lidar = obs[4:8] * MAX_RANGE

        dist = np.linalg.norm(goal_rel)
        if dist < 1e-6:
            return np.zeros(2, dtype=np.float32)

        # Attractive: unit vector toward goal, scaled to V_MAX.
        F_att = (goal_rel / dist) * K_ATT

        # Repulsive + tangent: lidar-only.
        F_rep = np.zeros(2)
        F_tan = np.zeros(2)
        tan_threshold = TAN_TRIGGER_FRAC * MAX_RANGE

        # Effective MAX_RANGE for the shifted 1/r form: distance from drone
        # edge to obstacle edge has max value MAX_RANGE - DRONE_RADIUS.
        max_range_eff = MAX_RANGE - DRONE_RADIUS
        for i in range(4):
            r_raw = float(lidar[i])
            if r_raw >= MAX_RANGE:
                continue
            # Shift by drone radius — repulsion is about clearance from the
            # drone's own hull, not from a point-particle.
            r = max(r_raw - DRONE_RADIUS, RANGE_FLOOR)
            mag = K_REP * (1.0 / r - 1.0 / max_range_eff)
            F_rep += -BEAM_DIRS[i] * mag

            # Tangent: rotate OUTWARD beam direction BEAM_DIRS[i] by ±90°.
            # Two perpendicular options — pick by a weighted sum of:
            #   (a) neighbor clearance on that side (avoid routing into another
            #       obstacle);
            #   (b) goal alignment (avoid routing away from goal).
            #
            # Clearance alone is too noisy — a cm-scale wall-vs-max-range
            # difference (2.92 vs 3.0) flips the sign and causes oscillation.
            # Goal alignment alone fails when the goal is collinear with the
            # blocking beam: dot products tie at 0 and the tiebreaker picks
            # the wrong side (stuck-against-wall case).
            #
            # Hybrid score: clearance_norm + goal_dot.
            # Both are ~[0, 1] (clearance/MAX_RANGE ∈ [0,1], goal_dot ∈ [-1,1]).
            # Still strictly sensor-explainable: goal direction is in obs.
            if r_raw < tan_threshold:
                bd = BEAM_DIRS[i]
                tan_ccw = np.array([-bd[1], bd[0]])    # rotate bd +90° (toward CCW neighbor axis)
                tan_cw = np.array([bd[1], -bd[0]])     # rotate bd -90° (toward CW neighbor axis)
                goal_dir = goal_rel / dist
                clear_ccw = float(lidar[(i + 1) % 4]) / MAX_RANGE
                clear_cw = float(lidar[(i - 1) % 4]) / MAX_RANGE
                score_ccw = clear_ccw + float(np.dot(tan_ccw, goal_dir))
                score_cw = clear_cw + float(np.dot(tan_cw, goal_dir))
                tan_dir = tan_ccw if score_ccw >= score_cw else tan_cw
                F_tan += K_TAN * mag * tan_dir

        F_net = F_att + F_rep + F_tan

        # Hard clip: preserve direction, cap magnitude at V_MAX.
        net_mag = np.linalg.norm(F_net)
        if net_mag > V_MAX:
            F_net = F_net * (V_MAX / net_mag)
        return F_net.astype(np.float32)
