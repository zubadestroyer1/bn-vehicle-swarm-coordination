from dataclasses import replace

import pytest

from nextgen.data.splits import UNSEEN_GRID3X3_ASYM
from nextgen.env import generate_random_demand, make_custom_demand
from nextgen.eval.platoon import CYCLE_S, FEEDER_OFFSETS, GREEN_S, HEADWAY_S, _source_seed, feeder_demand, release_platoons


def test_feeder_releases_preserve_routes_and_respect_green_and_headway():
    network = UNSEEN_GRID3X3_ASYM.build_network()
    weights = {
        lane: float(network.lanes[lane].from_junction in FEEDER_OFFSETS)
        for lane in network.entry_lane_ids
    }
    source = generate_random_demand(network, _source_seed(5041), 90., .8, per_entry_weights=weights)
    released = release_platoons(network, source, phase_offset_s=3.)
    before = {v.veh_id: v for v in source.vehicles}
    assert set(before) == {v.veh_id for v in released.vehicles}
    assert released.verify_integrity() and source.verify_integrity()
    assert released.cohort_sha256 != source.cohort_sha256
    assert released == release_platoons(network, source, phase_offset_s=3.)
    assert set(FEEDER_OFFSETS) == {network.lanes[v.origin_lane_id].from_junction for v in released.vehicles}
    last = {}
    for v in released.vehicles:
        original = before[v.veh_id]
        assert replace(v, t_arrive=original.t_arrive) == original
        assert v.t_arrive >= original.t_arrive
        lane = v.origin_lane_id
        offset = FEEDER_OFFSETS[network.lanes[lane].from_junction]
        assert 0 <= (v.t_arrive - 3 - offset) % CYCLE_S < GREEN_S
        if lane in last:
            assert v.t_arrive - last[lane] >= HEADWAY_S - 1e-8
        last[lane] = v.t_arrive

    # A queued pair arriving exactly at the end of green waits for the next cycle.
    leader = next(v for v in source.vehicles if network.lanes[v.origin_lane_id].from_junction == "W_1")
    pair = make_custom_demand(network, [replace(leader, veh_id=name, t_arrive=GREEN_S) for name in ("a", "b")])
    assert [v.t_arrive for v in release_platoons(network, pair, 0.).vehicles] == [CYCLE_S, CYCLE_S + HEADWAY_S]


def test_feeder_seed_mapping_stays_in_registered_range():
    assert [_source_seed(seed) for seed in (5041, 5043, 5047)] == [5001, 5003, 5007]
    with pytest.raises(ValueError):
        _source_seed(5039)


def test_mixed_fleet_changes_only_selected_vehicle_properties():
    network = UNSEEN_GRID3X3_ASYM.build_network()
    _, original, phase = feeder_demand(network, 5043)
    _, mixed, mixed_phase = feeder_demand(network, 5043, mixed_fleet=True)
    assert phase == mixed_phase
    assert mixed.verify_integrity() and mixed.cohort_sha256 != original.cohort_sha256
    assert mixed == feeder_demand(network, 5043, mixed_fleet=True)[1]
    vans = 0
    for before, after in zip(original.vehicles, mixed.vehicles, strict=True):
        if after.vtype == "delivery_van":
            vans += 1
            assert after == replace(
                before, vtype="delivery_van", length_m=6., width_m=2.05, wheelbase_m=3.6,
                a_max_mps2=1.6, v_max_mps=min(11., before.v_max_mps),
            )
        else:
            assert before == after
    assert vans == round(len(original.vehicles) * .20) > 0
