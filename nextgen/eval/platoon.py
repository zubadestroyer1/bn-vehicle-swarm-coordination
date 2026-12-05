"""Synthetic upstream signal platoons feeding the existing asymmetric 3×3 test grid.

Run from the checkout with `python -m nextgen.eval.platoon --arms neural_dbn_meu`.
The controller sees arrivals after the external feeders. Network delay is measured
from release. Feeder queueing time is reported separately and is identical for
every controller on a given cohort.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from typing import Any

import numpy as np

from nextgen.data.dataset import file_sha256
from nextgen.data.splits import UNSEEN_GRID3X3_ASYM
from nextgen.env import DemandCohort, RoadNetwork, generate_random_demand, make_custom_demand
from nextgen.eval.statistics import aggregate_episode_metrics, assert_arm_cohort_parity
from nextgen.eval.worker import _get_worker_grid_network, run_suite_a_task, worker_init


SCENARIO = "alternating_feeder_platoons"
MIXED_SCENARIO = "alternating_feeder_platoons_mixed_fleet"
DEFAULT_SEEDS = (5041, 5043, 5047)
FEEDER_SEED_START = 5040
SOURCE_DURATION_S = 90.0
SOURCE_RATE = 0.8
CYCLE_S = 40.0
GREEN_S = 16.0
HEADWAY_S = 1.8
FEEDER_OFFSETS = {"W_1": 0.0, "E_1": 0.0, "S_1": CYCLE_S / 2, "N_1": CYCLE_S / 2}
VAN_FRACTION = 0.20
VAN_DIMENSIONS = dict(length_m=6.0, width_m=2.05, wheelbase_m=3.6, a_max_mps2=1.6)
VAN_SPEED_CAP_MPS = 11.0
CHECKPOINT_NAMES = (
    "dbn_updater_v22.pt", "dbn_updater_v22_meta.json",
    "weaving_policy_v22.pt", "weaving_policy_v22_meta.json",
)


def _source_seed(feeder_seed: int) -> int:
    seed = UNSEEN_GRID3X3_ASYM.seed_min + feeder_seed - FEEDER_SEED_START
    if seed not in UNSEEN_GRID3X3_ASYM.seed_range:
        raise ValueError(f"Feeder seed {feeder_seed} has no registered source traffic seed")
    return seed


def release_platoons(network: RoadNetwork, source: DemandCohort, phase_offset_s: float) -> DemandCohort:
    """Delay source trips in per-lane FIFO queues until their approach receives green."""
    next_departure: dict[str, float] = {}
    released = []
    for vehicle in source.vehicles:
        lane_id = vehicle.origin_lane_id
        start = phase_offset_s + FEEDER_OFFSETS[network.lanes[lane_id].from_junction]
        t = max(vehicle.t_arrive, next_departure.get(lane_id, 0.0))
        phase = (t - start) % CYCLE_S
        if phase >= GREEN_S:
            t += CYCLE_S - phase
        t = round(t, 6)
        released.append(replace(vehicle, t_arrive=t))
        next_departure[lane_id] = t + HEADWAY_S
    last_arrival = max((v.t_arrive for v in released), default=0.0)
    return make_custom_demand(
        network, released, seed=source.seed, duration_s=max(source.duration_s, last_arrival)
    )


def feeder_demand(
    network: RoadNetwork, feeder_seed: int, *, mixed_fleet: bool = False
) -> tuple[DemandCohort, DemandCohort, float]:
    """Build the base O-D trips and replay their releases, optionally with synthetic delivery vans."""
    weights = {
        lane_id: float(network.lanes[lane_id].from_junction in FEEDER_OFFSETS)
        for lane_id in network.entry_lane_ids
    }
    source = generate_random_demand(
        network, _source_seed(feeder_seed), SOURCE_DURATION_S, SOURCE_RATE, per_entry_weights=weights
    )
    if mixed_fleet:
        # Separate RNG stream so vehicle classes never affect O-D assignments or signal phase.
        fleet_rng = np.random.default_rng(np.random.SeedSequence([feeder_seed, 1]))
        van_indices = set(fleet_rng.choice(
            len(source.vehicles), size=round(VAN_FRACTION * len(source.vehicles)), replace=False
        ).tolist())
        fleet = [
            replace(v, **VAN_DIMENSIONS, v_max_mps=min(v.v_max_mps, VAN_SPEED_CAP_MPS), vtype="delivery_van")
            if i in van_indices else v for i, v in enumerate(source.vehicles)
        ]
        source = make_custom_demand(network, fleet, seed=source.seed, duration_s=source.duration_s)
    phase_offset = float(np.random.default_rng(feeder_seed).integers(0, int(CYCLE_S)))
    return source, release_platoons(network, source, phase_offset), phase_offset


def _run_seed(
    feeder_seed: int, arms: tuple[str, ...], mixed_fleet: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    network = _get_worker_grid_network(UNSEEN_GRID3X3_ASYM.name)
    source, demand, phase_offset = feeder_demand(network, feeder_seed, mixed_fleet=mixed_fleet)
    original_arrivals = {v.veh_id: v.t_arrive for v in source.vehicles}
    releases = [
        dict(veh_id=v.veh_id, vtype=v.vtype, route_lane_ids=v.route_lane_ids,
             source_t=original_arrivals[v.veh_id], release_t=v.t_arrive)
        for v in demand.vehicles
    ]
    total_wait = sum(r["release_t"] - r["source_t"] for r in releases)
    rows = []
    for arm in arms:
        task = dict(
            topology_name=network.name, scenario_id=MIXED_SCENARIO if mixed_fleet else SCENARIO, seed=source.seed,
            duration_s=demand.duration_s, arrival_rate_veh_per_s=demand.arrival_rate_veh_per_s,
            max_time_s=420.0, arm=arm,
        )
        row, _ = run_suite_a_task(task, demand=demand)
        row.update(
            feeder_seed=feeder_seed, phase_offset_s=phase_offset, source_cohort_sha256=source.cohort_sha256,
            n_delivery_vans=sum(v.vtype == "delivery_van" for v in demand.vehicles),
            mean_external_wait_s=total_wait / max(1, len(demand.vehicles)),
        )
        rows.append(row)
    return rows, releases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=["neural_dbn_meu"])
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
        choices=range(FEEDER_SEED_START, FEEDER_SEED_START + len(UNSEEN_GRID3X3_ASYM.seed_range)),
        help="Feeder release seeds",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--mixed-fleet", action="store_true", help="Equip 20%% of trips with delivery-van kinematics")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/v2.2"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scenario = MIXED_SCENARIO if args.mixed_fleet else SCENARIO
    output = args.output or Path("outputs/delay_loop/platoon") / f"{scenario}.json"
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Specify unique controller arms and seeds")
    source_seeds = [_source_seed(seed) for seed in args.seeds]
    paths = [(args.checkpoint_dir / name).resolve(strict=True) for name in CHECKPOINT_NAMES]
    by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in args.arms}
    schedules = {}
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(args.seeds)), initializer=worker_init, initargs=tuple(map(str, paths))
    ) as pool:
        run_seed = partial(_run_seed, arms=tuple(args.arms), mixed_fleet=args.mixed_fleet)
        for rows, releases in pool.map(run_seed, args.seeds):
            for row in rows:
                by_arm[row["arm"]].append(row)
            schedules[rows[0]["feeder_seed"]] = releases
            print(f"Completed feeder seed {rows[0]['feeder_seed']}", flush=True)
    hashes = assert_arm_cohort_parity(by_arm, expected_keys=[f"{scenario}:seed={s}" for s in source_seeds])
    payload = dict(
        scenario=scenario, network=UNSEEN_GRID3X3_ASYM.name, source_rate_veh_per_s=SOURCE_RATE,
        source_duration_s=SOURCE_DURATION_S, cycle_s=CYCLE_S, green_s=GREEN_S, headway_s=HEADWAY_S,
        phase_start_offsets_s=FEEDER_OFFSETS, model_sha256={p.name: file_sha256(p) for p in paths},
        cohort_sha256_by_episode=hashes, schedules_by_feeder_seed=schedules, episodes=by_arm,
        summary={arm: aggregate_episode_metrics(rows) for arm, rows in by_arm.items()},
    )
    if args.mixed_fleet:
        payload["delivery_vans"] = dict(fraction=VAN_FRACTION, speed_cap_mps=VAN_SPEED_CAP_MPS, **VAN_DIMENSIONS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
