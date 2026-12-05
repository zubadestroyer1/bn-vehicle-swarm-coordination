import math
from types import SimpleNamespace

import numpy as np
import pytest

from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.env import build_grid_network
from nextgen.env.geometry import PolylinePath
from nextgen.env.obb import _crossing_cells, compute_cell_crossing_zone, compute_movement_conflict_zone, obb_corners
from nextgen.env.simulator import UpcomingJunctionRef, VehicleV2VState
from nextgen.eval.suites import build_arm_controller, build_suite_d_controller
from nextgen.policy import DBNWeavingPolicy
from nextgen.policy.meu import MEUConfig, select_meu_action
from nextgen.policy.occupied_crossing import OccupiedCrossings


def test_crossing_extents_use_both_vehicle_footprints():
    east = PolylinePath.from_points([(-10, 0), (10, 0)])
    north = PolylinePath.from_points([(0, -10), (0, 10)])
    zone = compute_movement_conflict_zone(
        "east", east, "north", north, length_m=2.1, width_m=1.1, length_b_m=8.1, width_b_m=4.1
    )
    reverse = compute_movement_conflict_zone(
        "north", north, "east", east, length_m=8.1, width_m=4.1, length_b_m=2.1, width_b_m=1.1
    )
    assert zone is not None and reverse is not None
    # Each interval extends by half of its own length plus half the other width,
    # rounded inward to the 0.25 m sample grid.
    assert (zone.s_enter_a, zone.s_exit_a) == (reverse.s_enter_b, reverse.s_exit_b) == (7, 13)
    assert (zone.s_enter_b, zone.s_exit_b) == (reverse.s_enter_a, reverse.s_exit_a) == (5.5, 14.5)


def test_missing_dimensions_default_independently():
    east = PolylinePath.from_points([(-10, 0), (10, 0)])
    north = PolylinePath.from_points([(0, -10), (0, 10)])
    movements = ("east", east, "north", north)
    default = compute_movement_conflict_zone(*movements)
    assert default is not None
    assert (default.s_enter_a, default.s_exit_a, default.s_enter_b, default.s_exit_b) == (7, 13, 7, 13)
    assert default == compute_movement_conflict_zone(*movements, length_b_m=4.5, width_b_m=1.85)
    assert compute_movement_conflict_zone(*movements, length_b_m=8) == (
        compute_movement_conflict_zone(*movements, length_b_m=8, width_b_m=1.85)
    )
    assert compute_movement_conflict_zone(*movements, width_b_m=4) == (
        compute_movement_conflict_zone(*movements, length_b_m=4.5, width_b_m=4)
    )


def _straight_paths(x, y, dx, dy):
    points = [(x + t * dx, y + t * dy) for t in (-5, 0, 20, 25)]
    return tuple(PolylinePath.from_points([a, b]) for a, b in zip(points, points[1:]))


def test_crossing_cells_enclose_both_analytical_footprint_intervals():
    east = _straight_paths(-10, 0, 1, 0)
    north = _straight_paths(0, -10, 0, 1)
    z = compute_cell_crossing_zone("e", east, 2.1, 1.1, "n", north, 8.1, 4.1)
    rev = compute_cell_crossing_zone("n", north, 8.1, 4.1, "e", east, 2.1, 1.1)
    assert (z.s_enter_a, z.s_exit_a, z.s_enter_b, z.s_exit_b) == (
        rev.s_enter_b, rev.s_exit_b, rev.s_enter_a, rev.s_exit_a,
    )
    # Exact projected entry on the first path is 10 - (2.1 + 4.1)/2.
    for start, end, analytic in ((z.s_enter_a, z.s_exit_a, 6.9), (z.s_enter_b, z.s_exit_b, 5.4)):
        assert analytic - 0.100001 <= start <= analytic + 1e-9
        assert 20 - analytic - 1e-9 <= end <= 20 - analytic + 0.100001
    separated = _straight_paths(-10, 3, 1, 0)
    assert compute_cell_crossing_zone("e", east, 2.1, 1.1, "p", separated, 8.1, 4.1) is None


def test_crossing_between_point_samples_is_detected():
    east = _straight_paths(-10, 0, 1, 0)
    north = _straight_paths(0.125, -10.125, 0, 1)
    assert compute_movement_conflict_zone("e", east[1], "n", north[1], length_m=0.04, width_m=0.04) is None
    zone = compute_cell_crossing_zone("e", east, 0.04, 0.04, "n", north, 0.04, 0.04)
    assert zone.s_enter_a < 10.125 < zone.s_exit_a and zone.s_enter_b < 10.125 < zone.s_exit_b


def test_rotating_vehicle_fits_inside_its_swept_cell(junction):
    veh = _broadcast(junction, "WN", 0, length=7.2)
    mov = junction.movements[veh.upcoming_movement_id]
    paths = (junction.lanes[mov.from_lane_id].path, mov.path, junction.lanes[mov.to_lane_id].path)
    cells = _crossing_cells(paths, veh.L, veh.W)
    inside = (cells.start >= 0) & (cells.end <= mov.length_m)
    center = cells.center[inside]
    yaw = cells.yaw[inside]
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        dist = cells.start[inside] * (1 - fraction) + cells.end[inside] * fraction
        x, y, pose_yaw, _ = mov.path.eval(dist)
        corners = obb_corners(np.column_stack((x, y)), pose_yaw, veh.L, veh.W)
        dx, dy = (corners - center[:, None, :]).transpose(2, 0, 1)
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        assert np.all(np.abs(c * dx + s * dy) <= cells.length[inside, None] * 0.5 + 1e-9)
        assert np.all(np.abs(-s * dx + c * dy) <= cells.width[inside, None] * 0.5 + 1e-9)


@pytest.mark.parametrize(("path_length", "with_lanes"), [(1, False), (6, False), (6, True)])
def test_each_vehicle_gets_its_own_path_extension(path_length, with_lanes):
    # Overlapping straight movements expose the whole sampling interval.
    path = PolylinePath.from_points([(0, 0), (path_length, 0)])
    incoming = PolylinePath.from_points([(-10, 0), (0, 0)]) if with_lanes else None
    outgoing = PolylinePath.from_points([(path_length, 0), (path_length + 10, 0)]) if with_lanes else None
    params = dict(
        length_m=2, length_b_m=8,
        from_path_a=incoming, from_path_b=incoming, to_path_a=outgoing, to_path_b=outgoing,
    )
    zone = compute_movement_conflict_zone("a", path, "b", path, **params)
    assert zone is not None
    assert (zone.s_enter_a, zone.s_exit_a) == (-1, path_length + 1)
    assert (zone.s_enter_b, zone.s_exit_b) == (-4, path_length + 4)

    zone = compute_movement_conflict_zone("a", path, "b", path, extension_m=0.5, **params)
    assert zone is not None
    assert (zone.s_enter_a, zone.s_exit_a) == (zone.s_enter_b, zone.s_exit_b) == (-0.5, path_length + 0.5)


@pytest.fixture(scope="module")
def junction():
    return build_grid_network(1, 1)


def _broadcast(net, route, progress, *, length=4.5):
    """Place a V2V snapshot at signed progress along a one-junction movement."""
    origin, destination = route
    incoming = net.lanes[f"{origin}_0_to_J_0_0_0"]
    outgoing = net.lanes[f"J_0_0_to_{destination}_0_0"]
    mov = net.movements[f"{incoming.lane_id}->{outgoing.lane_id}"]
    on_movement = 0 <= progress <= mov.length_m
    cleared = progress > mov.length_m
    if progress < 0:
        x, y, yaw, _ = incoming.path.eval_scalar(incoming.length_m + progress)
    elif cleared:
        x, y, yaw, _ = outgoing.path.eval_scalar(progress - mov.length_m)
    else:
        x, y, yaw, _ = mov.path.eval_scalar(progress)
    route_length = incoming.length_m + mov.length_m + outgoing.length_m
    s_route = incoming.length_m + progress
    return VehicleV2VState(
        id=route, x=x, y=y, yaw=yaw, v=4.0, a=0.0, s_route=s_route,
        route_length=route_length, route_remaining=route_length - s_route,
        current_lane_id=None if on_movement else (outgoing.lane_id if cleared else incoming.lane_id),
        current_movement_id=mov.movement_id if on_movement else None, in_junction=on_movement,
        current_junction=mov.junction_id if on_movement else None,
        upcoming_movement_id=None if cleared else mov.movement_id,
        dist_to_junction=math.inf if cleared else -progress, turn_intent="NONE" if cleared else mov.turn,
        free_eta=max(0.0, -progress / 4), L=length, W=1.85, v_max=12.0, a_max=2.0, a_min=-6.0,
        speed_limit=mov.speed_limit_mps, signal_state="o", leader_id=None, leader_gap_m=math.inf,
        leader_v=0.0, upcoming_junctions=() if cleared else (
            UpcomingJunctionRef(mov.junction_id, mov.movement_id, -progress, on_movement,
                                max(0.0, -progress / 4), mov.turn),
        ),
    )


@pytest.mark.parametrize(
    ("east_progress", "north_progress", "expected"),
    [
        (10.75, -1, {"SN": 5.25}),  # East occupies, north approaches.
        (-1, 7.25, {"WE": 8.75}),   # North occupies, east approaches.
        (0, 0, {}),                 # Both are inside the junction, before their crossing.
        (10.75, 7.25, {}),          # Both occupy the crossing.
        (15, -1, {}),               # East has cleared, north approaches.
        (10.75, 12, {}),            # East occupies, north has already cleared.
    ],
)
def test_occupied_crossing_only_gates_the_approaching_vehicle(junction, east_progress, north_progress, expected):
    east = _broadcast(junction, "WE", east_progress)
    north = _broadcast(junction, "SN", north_progress)
    assert OccupiedCrossings().entry_distances(junction, {"SN": north, "WE": east}, 100.0) == expected


def test_long_vehicle_retains_occupancy_until_rear_clears(junction):
    tracked = OccupiedCrossings()
    north = _broadcast(junction, "SN", -1)

    def entries(east_progress, length):
        east = _broadcast(junction, "WE", east_progress, length=length)
        return tracked.entry_distances(junction, {"WE": east, "SN": north}, 100.0)

    # The standard car clears before reaching the end of the 18 m movement.
    assert entries(17.5, 4.5) == {}
    assert entries(17.5, 16) == {"SN": 5.25}
    # After the centre transitions to the outbound lane, V2V drops the movement reference.
    assert entries(19, 16) == {"SN": 5.25}
    tracked.reset()
    assert entries(19, 16) == {}
    # In a fresh episode, release as soon as the rear clears this specific crossing.
    assert entries(17.5, 16) == {"SN": 5.25}
    assert entries(20, 16) == {}


@pytest.mark.parametrize(("occupant", "progress", "approach"), [("WE", 1, "WS"), ("SN", 17, "WN")])
def test_shared_incoming_or_outgoing_lane_does_not_apply_crossing_gate(junction, occupant, progress, approach):
    states = {
        occupant: _broadcast(junction, occupant, progress),
        approach: _broadcast(junction, approach, -7),
    }
    assert OccupiedCrossings().entry_distances(junction, states, 100.0) == {}


@pytest.mark.parametrize(("entry_distance", "expected"), [(5.0, 2.0), (4.5, 0.2), (2.0, -6.0)])
def test_meu_keeps_feasible_action_or_brakes_before_occupied_entry(junction, entry_distance, expected):
    state = _broadcast(junction, "WE", -1)
    ctx = SimpleNamespace(
        state=state, parents=(), upcoming_movement=junction.movements[state.upcoming_movement_id],
        occupied_crossing_distance_m=entry_distance,
    )
    stock = select_meu_action(ctx, junction, 2.0, config=MEUConfig(risk_matched_progress=True))
    assert stock.a_star == 2.0
    # At 4 m/s, the fastest choice needs 4.66 m to stop after a tick.
    # A 0.2 m/s² command needs 4.41 m, and maximum braking still needs 3.74 m.
    checked = select_meu_action(
        ctx, junction, 2.0, config=MEUConfig(risk_matched_progress=True, check_occupied_crossing=True)
    )
    assert checked.a_star == expected
    assert math.isfinite(checked.utility_star)


@pytest.mark.parametrize("factory", [build_arm_controller, build_suite_d_controller])
def test_only_occupied_crossing_arm_enables_entry_gate(factory, junction):
    dbn, policy = NeuralDBNUpdater(), DBNWeavingPolicy()
    config = MEUConfig(gamma_dev=0.75)
    broadcasts = {"WE": _broadcast(junction, "WE", 10.75), "SN": _broadcast(junction, "SN", -1)}
    for arm in ("neural_dbn_meu", "neural_dbn_meu_crossing_hold", "neural_dbn_meu_risk_matched",
                "neural_dbn_meu_occupied_crossing"):
        controller = factory(arm, dbn, policy, config, seed=42)[-1]
        assert controller.mode == "meu"
        assert controller.meu_config.check_occupied_crossing == (arm == "neural_dbn_meu_occupied_crossing")
        assert controller.meu_config.gamma_dev == config.gamma_dev
        if arm == "neural_dbn_meu_occupied_crossing":
            assert controller.meu_config.risk_matched_progress
            assert not controller.hold_crossing_priority
        controller.reset(junction)
        contexts = controller.infer_contexts(junction, broadcasts, 0.0).contexts
        expected = 5.25 if arm == "neural_dbn_meu_occupied_crossing" else math.inf
        assert contexts["SN"].occupied_crossing_distance_m == expected
        assert math.isinf(contexts["WE"].occupied_crossing_distance_m)
    assert not config.check_occupied_crossing
