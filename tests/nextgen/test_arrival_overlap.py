"""Prospective crossing decisions on a one-junction road geometry."""

from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_CROSSING, CONFLICT_SUBTYPE_MERGING, EDGE_TYPE_CONFLICT, EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
)
from nextgen.env import build_grid_network
from nextgen.env.geometry import jerk_stopping_distance
from nextgen.eval.suites import build_arm_controller, build_suite_d_controller
from nextgen.policy import DBNWeavingPolicy
from nextgen.policy.meu import MEUConfig, select_meu_action
from nextgen.policy.occupied_crossing import OccupiedCrossings, _cycle_holds
from test_occupied_crossing import _broadcast


@pytest.fixture(scope="module")
def junction():
    return build_grid_network(1, 1)


def _travel(speed):
    return speed * np.arange(31) / 10


def _constraints(tracker, net, snapshots, forecasts, timestamp=0.0):
    states = {st.id: st for st in snapshots}
    observed = tracker.entry_distances(net, states, 100.0)
    predicted = tracker.arrival_constraints(net, states, forecasts, timestamp)
    return observed, predicted


def test_overlapping_windows_keep_first_stop_line_priority_until_reset(junction):
    tracker = OccupiedCrossings()
    forecasts = {"WE": _travel(6), "SN": _travel(5)}
    east, north = _broadcast(junction, "WE", -2), _broadcast(junction, "SN", -4)
    observed, predicted = _constraints(tracker, junction, [north, east], forecasts)
    assert observed == {}
    assert set(predicted) == {"SN"}
    [(entry, deadline)] = predicted["SN"]
    assert entry == 8.25
    # East travels 15.75 m to its exit at 6 m/s.
    assert deadline == pytest.approx(15.75 / 6, abs=0.1)

    # The north approach subsequently nears the stop line ahead of east.
    east, north = _broadcast(junction, "WE", -1), _broadcast(junction, "SN", -0.5)
    _, predicted = _constraints(tracker, junction, [east, north], forecasts, 1.0)
    assert set(predicted) == {"SN"}
    tracker.reset()
    _, predicted = _constraints(tracker, junction, [east, north], forecasts, 0.0)
    assert set(predicted) == {"WE"}


@pytest.mark.parametrize("reverse", [False, True])
def test_simultaneous_stop_line_estimates_use_vehicle_id_for_priority(junction, reverse):
    snapshots = [_broadcast(junction, "WE", -2), _broadcast(junction, "SN", -2)]
    if reverse:
        snapshots.reverse()
    _, predicted = _constraints(
        OccupiedCrossings(), junction, snapshots, {st.id: _travel(6) for st in snapshots}
    )
    assert set(predicted) == {"WE"}


@pytest.mark.parametrize("north_travel", [
    pytest.param(_travel(3), id="separate-arrival-windows"),
    pytest.param(np.minimum(_travel(6), 4), id="stops-before-entry"),
    pytest.param(_travel(2), id="reaches-entry-after-horizon"),
])
def test_separated_or_unreached_crossings_do_not_restrict_traffic(junction, north_travel):
    states = [_broadcast(junction, "WE", -2), _broadcast(junction, "SN", -4)]
    assert _constraints(
        OccupiedCrossings(), junction, states, {"WE": _travel(7), "SN": north_travel}
    ) == ({}, {})


def test_predicted_stop_on_exit_boundary_keeps_interval_open(junction):
    east, north = _broadcast(junction, "WE", -2), _broadcast(junction, "SN", -4)
    _, predicted = _constraints(
        OccupiedCrossings(), junction, [east, north],
        {"WE": np.minimum(_travel(7), 15.75), "SN": _travel(3)},
    )
    assert set(predicted) == {"SN"}
    [window] = predicted["SN"]
    assert window == pytest.approx((8.25, 3.0))


def test_stopped_head_of_lane_prevents_follower_from_reserving(junction):
    front = _broadcast(junction, "WE", -1)
    follower = replace(_broadcast(junction, "WE", -7), id="follower")
    north = _broadcast(junction, "SN", -4)
    forecasts = {front.id: _travel(0), follower.id: _travel(9), north.id: _travel(6)}
    # The follower's nominal trajectory crosses north's during the horizon.
    tracked = OccupiedCrossings()
    _, predicted = _constraints(
        tracked, junction, [north, follower], {st.id: forecasts[st.id] for st in (north, follower)}
    )
    assert predicted
    _, predicted = _constraints(tracked, junction, [follower, front, north], forecasts, 0.1)
    assert predicted == {}


def test_follower_retains_stopping_room_for_a_car_braking_into_its_path(junction):
    tracker = OccupiedCrossings(cell_boundary=True, yield_to_braking_entry=True)
    east, north = _broadcast(junction, "WE", 5), _broadcast(junction, "SN", 5)
    zone = tracker._zone(junction, junction.movements[east.current_movement_id],
                         junction.movements[north.current_movement_id], east, north)
    east = replace(_broadcast(junction, "WE", zone.s_enter_a - 0.6), v=1., a=-0.6)
    north = replace(_broadcast(junction, "SN", zone.s_enter_b - 3.5), v=1.4, a=2., leader_id="ahead")
    ahead = replace(_broadcast(junction, "SN", zone.s_enter_b + 1), id="ahead")
    states = {st.id: st for st in (east, north, ahead)}
    plans = {"WE": _travel(1), "SN": _travel(4), "ahead": _travel(4)}

    def limits(snapshots, forecasts):
        tracker.entry_distances(junction, snapshots, 100., crossing_yielders={})
        return tracker.arrival_constraints(junction, snapshots, forecasts, 0.)

    assert limits(states, plans)["SN"] == [(pytest.approx(3.5), None)]
    assert "SN" not in limits(states, {**plans, "WE": np.minimum(plans["WE"], 0.55)})
    assert "SN" not in limits({**states, "WE": replace(east, a=-1.)}, plans)  # stops before entry
    assert "SN" not in limits({**states, "WE": replace(east, a=-0.01)}, plans)  # clears while braking
    assert "SN" not in limits({**states, "SN": replace(north, leader_id=None)}, plans)
    assert limits(states, plans)["SN"]  # no stale reservations across updates or reset
    tracker.reset()
    assert tracker.arrival_constraints(junction, states, plans, 0.) == {}


@pytest.mark.parametrize(("first", "second"), [("WE", "WS"), ("SN", "WN")])
def test_common_incoming_or_outgoing_lane_uses_existing_rules(junction, first, second):
    states = [_broadcast(junction, first, -2), _broadcast(junction, second, -3)]
    assert _constraints(
        OccupiedCrossings(), junction, states, {first: _travel(9), second: _travel(8)}
    ) == ({}, {})


def test_physical_occupancy_takes_precedence_over_forecast(junction):
    east, north = _broadcast(junction, "WE", 10.75), _broadcast(junction, "SN", -1)
    observed, predicted = _constraints(
        OccupiedCrossings(), junction, [east, north], {"WE": _travel(4), "SN": _travel(8)}
    )
    assert observed == {"SN": 5.25}
    assert predicted == {}


def test_clearance_requires_yielding_outside_an_occupied_crossing(junction):
    tracker = OccupiedCrossings(cell_boundary=True)
    occupant = _broadcast(junction, "WE", 10.75)
    waiting = replace(_broadcast(junction, "SN", -1), v=0.0)
    allowed = {"WE": {("J_0_0", "SN")}}
    for yielder, expected in [
        (waiting, allowed), (replace(waiting, v=0.1), {}),
        (replace(waiting, v=2., a=-2.), allowed), (replace(waiting, v=6., a=-1.), {}),
    ]:
        yielding = {}
        states = {st.id: st for st in (occupant, yielder)}
        entries = tracker.entry_distances(junction, states, 100., crossing_yielders=yielding)
        assert set(entries) == {"SN"} and entries["SN"] > 0
        assert yielding == expected
    both_inside = replace(_broadcast(junction, "SN", 10.75), v=0.0)
    yielding = {}
    tracker.entry_distances(junction, {"WE": occupant, "SN": both_inside}, 100., crossing_yielders=yielding)
    assert yielding == {}


def test_clearance_only_drops_reciprocal_crossing_risk_at_that_junction(junction, monkeypatch):
    from nextgen.policy import meu

    state = _broadcast(junction, "WE", 10.75)
    edges = [
        ("J_0_0", "SN", EDGE_TYPE_CONFLICT, CONFLICT_SUBTYPE_CROSSING),
        ("other", "SN", EDGE_TYPE_CONFLICT, CONFLICT_SUBTYPE_CROSSING),
        ("J_0_0", "SN", EDGE_TYPE_CONFLICT, CONFLICT_SUBTYPE_MERGING),
        ("J_0_0", "other", EDGE_TYPE_CONFLICT, CONFLICT_SUBTYPE_CROSSING),
        ("J_0_0", "SN", EDGE_TYPE_FOLLOW, 0),
        ("J_0_0", "pedestrian", EDGE_TYPE_PEDESTRIAN, 0),
    ]
    parents = [SimpleNamespace(junction_id=jid, parent_id=vid, edge_type=kind, conflict_subtype=sub, omega=1.)
               for jid, vid, kind, sub in edges]
    ctx = SimpleNamespace(state=state, parents=parents, upcoming_movement=junction.movements[state.upcoming_movement_id],
                          occupied_crossing_distance_m=math.inf, crossing_yielders={("J_0_0", "SN")})
    scored = []

    def score(parent, travel, *args):
        scored.append(parent)
        return np.zeros(travel.shape[1])

    monkeypatch.setattr(meu, "_conflict_parent_risk", score)
    monkeypatch.setattr(meu, "_follow_parent_risk", score)
    with pytest.raises(ValueError, match="occupied-entry check"):
        MEUConfig(clear_occupied_crossing=True)
    select_meu_action(ctx, junction, 0., config=MEUConfig(check_occupied_crossing=True, clear_occupied_crossing=True))
    assert scored == parents[1:]
    scored.clear()
    select_meu_action(ctx, junction, 0.)
    assert scored == parents


def test_anticipates_an_unavoidable_third_car_wait_only_while_it_can_still_stop(junction):
    # The middle car must stop at 2.3 m for front, inside its crossing with entrant.
    bounds = {
        "middle": {"front": (2.3, 11.), "entrant": (0.55, 8.2)},
        "front": {"middle": (-0.1, 9.2), "entrant": (2.4, 11.7)},
        "entrant": {"front": (0.74, 9.5), "middle": (3.6, 11.2)},
    }
    vehicle = _broadcast(junction, "WE", 4)
    states = {"front": vehicle, "middle": replace(vehicle, v=1.56, a=1.78),
              "entrant": replace(vehicle, v=1.42, a=-1.05)}
    waits = [("middle", "front", 2.3)]
    occupied = {"middle": 2.3}
    expected = {("entrant", "front"): 0.74}
    assert _cycle_holds(bounds, waits, occupied, states, 4.) == expected
    assert _cycle_holds(bounds, [], occupied, states, 4.) == {}
    assert _cycle_holds(bounds, waits, {"middle": 0.2}, states, 4.) == {}
    assert _cycle_holds(bounds, waits, {**occupied, "entrant": 0.3}, states, 4.) == {}
    assert _cycle_holds(bounds, waits, occupied, {**states, "middle": replace(vehicle, v=0.)}, 4.) == {}
    assert _cycle_holds(bounds, waits, occupied, {**states, "entrant": replace(vehicle, v=5.)}, 4.) == {}
    # If the middle car clears the third car's path before it stops, no cycle can form.
    bounds["middle"]["entrant"] = (0.55, 2.0)
    assert _cycle_holds(bounds, waits, occupied, states, 4.) == {}


@pytest.mark.parametrize(("windows", "expected_command"), [
    pytest.param([(4.5, 0.5)], 2.0, id="winner-clears-before-entry"),
    pytest.param([(4.5, 1.0)], 1.0, id="highest-lower-feasible-command"),
    pytest.param([(2.5, 1.0)], -6.0, id="even-maximum-braking-is-late"),
    pytest.param([(8.0, 1.5), (4.5, 1.0)], 1.0, id="satisfy-both-deadlines"),
])
def test_meu_keeps_vehicle_before_entry_through_clearance(junction, windows, expected_command):
    state = _broadcast(junction, "WE", -2)
    ctx = SimpleNamespace(
        state=state, parents=(), upcoming_movement=junction.movements[state.upcoming_movement_id],
        occupied_crossing_distance_m=math.inf,
    )
    config = MEUConfig(risk_matched_progress=True, check_occupied_crossing=True, check_arrival_overlap=True)
    nominal = select_meu_action(ctx, junction, 2.0, config=config)
    assert nominal.a_star == 2.0
    assert nominal.predicted_travel_m.shape == (31,)
    assert nominal.predicted_travel_m[0] == 0
    assert np.all(np.diff(nominal.predicted_travel_m) >= 0)
    observed = select_meu_action(ctx, junction, 2.0, config=replace(config, check_arrival_overlap=False))
    assert observed.a_star == nominal.a_star
    assert observed.predicted_travel_m is None
    # At one second +1.0 has moved 4.426 m, +1.5 has moved 4.564 m,
    # and maximum braking has moved 3.230 m.
    result = select_meu_action(ctx, junction, 2.0, config=config, arrival_constraints=windows)
    assert result.a_star == expected_command
    assert math.isfinite(result.utility_star)


@pytest.mark.parametrize("factory", [build_arm_controller, build_suite_d_controller])
def test_only_arrival_overlap_arm_applies_forecast_filter(factory):
    dbn, policy, config = NeuralDBNUpdater(), DBNWeavingPolicy(), MEUConfig()
    prospective = factory("neural_dbn_meu_arrival_overlap", dbn, policy, config, seed=42)[-1]
    observed = factory("neural_dbn_meu_occupied_crossing", dbn, policy, config, seed=42)[-1]
    assert prospective.mode == "meu"
    assert prospective.meu_config.risk_matched_progress
    assert prospective.meu_config.check_occupied_crossing
    assert prospective.meu_config.check_arrival_overlap
    assert observed.meu_config.check_occupied_crossing
    assert not observed.meu_config.check_arrival_overlap
    assert not config.check_arrival_overlap
    assert not prospective.meu_config.preserve_stopping_room
    stopping = factory("neural_dbn_meu_stopping_room", dbn, policy, config, seed=42)[-1]
    assert stopping.meu_config.preserve_stopping_room
    assert stopping.meu_config.check_arrival_overlap and stopping.meu_config.check_occupied_crossing
    boundary = factory("neural_dbn_meu_crossing_boundary", dbn, policy, config, seed=42)[-1]
    assert boundary.meu_config == replace(prospective.meu_config, cell_crossing_boundary=True)
    assert boundary._occupied_crossings.cell_boundary and not prospective._occupied_crossings.cell_boundary
    clearance = factory("neural_dbn_meu_occupied_clearance", dbn, policy, config, seed=42)[-1]
    assert clearance.meu_config == replace(boundary.meu_config, clear_occupied_crossing=True)
    early = factory("neural_dbn_meu_early_yield", dbn, policy, config, seed=42)[-1]
    assert early.meu_config == replace(clearance.meu_config, yield_to_braking_entry=True)
    with pytest.raises(ValueError, match="Early yielding"):
        MEUConfig(yield_to_braking_entry=True)


@pytest.mark.parametrize(("priority_speed", "waiting_speed", "needs_room"), [
    (7, 5, True),   # The nominally stopped priority car can reach the crossing in time.
    (1, 5, False),  # The priority car cannot reach the crossing in three seconds.
    (3, 12, False),  # The other vehicle can clear the crossing first.
    (7, 0, False),  # The yielding vehicle is already stopped short.
])
def test_preserve_room_for_possible_acceleration(junction, priority_speed, waiting_speed, needs_room):
    vehicles = [_broadcast(junction, "WE", -2), _broadcast(junction, "SN", -4)]
    states = {v.id: v for v in vehicles}
    tracker = OccupiedCrossings()
    tracker.entry_distances(junction, states, 100)
    plans = {"WE": _travel(0), "SN": _travel(waiting_speed)}
    assert tracker.arrival_constraints(junction, states, plans, 0.0) == {}
    possible = {"WE": _travel(priority_speed), "SN": _travel(max(waiting_speed, 5))}
    limits = tracker.arrival_constraints(junction, states, plans, 0.0, accelerating_forecasts=possible)
    assert limits == ({"SN": [(8.25, None)]} if needs_room else {})


def test_stopping_room_filter_acts_at_braking_boundary(junction):
    state = _broadcast(junction, "WE", -2)
    ctx = SimpleNamespace(state=state, parents=(), upcoming_movement=junction.movements[state.upcoming_movement_id],
                          occupied_crossing_distance_m=math.inf)
    cfg = MEUConfig(preserve_stopping_room=True)
    nominal = select_meu_action(ctx, junction, 2, config=cfg)
    assert np.all(nominal.accelerating_travel_m >= nominal.predicted_travel_m)
    assert select_meu_action(ctx, junction, 2, config=cfg, arrival_constraints=[(50, None)]).a_star == nominal.a_star
    entry = 4.7
    assert jerk_stopping_distance(state.v, state.a, state.a_min, cfg.j_max_mps3) < entry
    selected = select_meu_action(ctx, junction, 2, config=cfg, arrival_constraints=[(entry, None)])
    assert selected.a_star < nominal.a_star
    # With v=4 and no curve or speed cap in the next 0.10 s, the command
    # changes acceleration by at most 0.4 m/s². Reconstruct the braking budget.
    def budget(command):
        a = np.clip(command, -0.4, 0.4)
        v = state.v + 0.1 * a
        return 0.05 * (state.v + v) + jerk_stopping_distance(v, a, state.a_min, cfg.j_max_mps3, dt_ctrl=0.1)
    assert budget(selected.a_star) < entry <= budget(nominal.a_star)
