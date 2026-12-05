"""Observed and forecast occupancy of shared crossing intervals using vehicle geometry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations
import math

import numpy as np

from nextgen.env.geometry import ConflictZone, compute_movement_conflict_zone, jerk_stopping_distance
from nextgen.env.network import Movement, RoadNetwork
from nextgen.env.obb import compute_cell_crossing_zone
from nextgen.env.simulator import VehicleV2VState
from nextgen.policy.meu import CROSSING_FORECAST_TIMES_S


def _arrival_window(travel: np.ndarray, entry_m: float, exit_m: float) -> tuple[float, float] | None:
    if entry_m <= 0 or travel[-1] < entry_m:
        return None

    def reach_time(distance: float, *, clearing: bool = False) -> float:
        # A stationary vehicle at the exit boundary still occupies it.
        i = int(np.searchsorted(travel, distance, side="right" if clearing else "left"))
        if i == len(travel):
            return float(CROSSING_FORECAST_TIMES_S[-1])
        # First crossing of a positive distance, including a stop exactly at the boundary.
        fraction = (distance - travel[i - 1]) / (travel[i] - travel[i - 1])
        previous_t, next_t = CROSSING_FORECAST_TIMES_S[i - 1:i + 1]
        return float(previous_t + fraction * (next_t - previous_t))

    return reach_time(entry_m), reach_time(exit_m, clearing=True)


def _already_yielding(state: VehicleV2VState, distance: float) -> bool:
    # Reserve a control interval of travel, then stop at the observed deceleration.
    return state.v <= 1e-9 or (state.a < 0 and (
        state.v * CROSSING_FORECAST_TIMES_S[1] + state.v**2 / (-2 * state.a) < distance
    ))


def _braking_car_arrives_first(
    car: VehicleV2VState, entry: float, exit_m: float, other: VehicleV2VState, other_entry: float,
) -> bool:
    """At observed braking, car enters first and would come to rest inside the shared interval."""
    if car.a >= 0 or car.v <= 0:
        return False
    speed_sq_at_entry = car.v**2 + 2 * car.a * entry
    if speed_sq_at_entry < 0 or car.v**2 + 2 * car.a * exit_m > 0:
        return False
    time_to_entry = 2 * entry / (car.v + math.sqrt(speed_sq_at_entry))
    # Giving the other car full acceleration immediately is a lower bound on its arrival time.
    fastest_other = 2 * other_entry / (other.v + math.sqrt(other.v**2 + 2 * other.a_max * other_entry))
    return time_to_entry <= CROSSING_FORECAST_TIMES_S[-1] and time_to_entry < fastest_other


def _cycle_holds(
    bounds: dict[str, dict[str, tuple[float, float]]], waits: list[tuple[str, str, float]],
    occupied: Mapping[str, float], states: Mapping[str, VehicleV2VState], j_max: float,
) -> dict[tuple[str, str], float]:
    """Keep a third car from occupying the exit needed by the head of a stopped queue."""
    holds = {}
    if not waits:
        return holds
    stopping = {vid: jerk_stopping_distance(states[vid].v, states[vid].a, states[vid].a_min, j_max)
                for vid in bounds}
    for middle, front, stop_at in waits:
        if occupied[middle] < stop_at:
            continue  # A nearer occupied crossing sets this car's stopping line.
        for entrant, (begin, end) in bounds[middle].items():
            if entrant not in bounds[front] or not (begin <= stop_at <= end and begin <= stopping[middle]):
                continue
            # Middle is in, or cannot stop before, its crossing with entrant.
            # Its occupied stopping line lies inside that same interval.
            wait_for_middle = bounds[entrant][middle][0]
            if wait_for_middle <= 0 or bounds[front][entrant][0] <= 0:
                continue
            entry, exit_m = bounds[entrant][front]
            nearest_stop = min(wait_for_middle, occupied.get(entrant, math.inf))
            if stopping[entrant] < entry <= nearest_stop <= exit_m:
                holds[entrant, front] = entry
    return holds


class OccupiedCrossings:
    def __init__(self, *, cell_boundary: bool = False, j_max_mps3: float = 4.0,
                 yield_to_braking_entry: bool = False) -> None:
        self.cell_boundary = cell_boundary
        self.j_max_mps3 = j_max_mps3
        self.yield_to_braking_entry = yield_to_braking_entry
        self._braking_entries: list[tuple[str, float, str, float]] = []
        self._network: RoadNetwork | None = None
        self._zones: dict[tuple[str, str, float, float, float, float], ConflictZone | None] = {}
        self._starts: dict[tuple[str, str], float] = {}
        self._arrival_ranks: dict[tuple[str, str], float] = {}

    def reset(self) -> None:
        self._braking_entries.clear()
        self._starts.clear()
        self._arrival_ranks.clear()

    def _zone(
        self, network: RoadNetwork, a: Movement, b: Movement, va: VehicleV2VState, vb: VehicleV2VState,
    ) -> ConflictZone | None:
        key = (a.movement_id, b.movement_id, va.L, va.W, vb.L, vb.W)
        if key not in self._zones:
            incoming_a, outgoing_a = network.lanes[a.from_lane_id].path, network.lanes[a.to_lane_id].path
            incoming_b, outgoing_b = network.lanes[b.from_lane_id].path, network.lanes[b.to_lane_id].path
            if self.cell_boundary:
                self._zones[key] = compute_cell_crossing_zone(
                    a.movement_id, (incoming_a, a.path, outgoing_a), va.L, va.W,
                    b.movement_id, (incoming_b, b.path, outgoing_b), vb.L, vb.W,
                )
            else:
                self._zones[key] = compute_movement_conflict_zone(
                    a.movement_id, a.path, b.movement_id, b.path,
                    length_m=va.L, width_m=va.W, length_b_m=vb.L, width_b_m=vb.W,
                    from_path_a=incoming_a, to_path_a=outgoing_a, from_path_b=incoming_b, to_path_b=outgoing_b,
                )
        return self._zones[key]

    def entry_distances(
        self, network: RoadNetwork, states: Mapping[str, VehicleV2VState], r_comm_m: float,
        *, crossing_yielders: dict[str, set[tuple[str, str]]] | None = None,
    ) -> dict[str, float]:
        """Find occupied entries and identify vehicles already yielding to each occupant."""
        if self._network is not network:
            self.reset()
            self._zones.clear()
            self._network = network

        starts: dict[tuple[str, str], float] = {}
        for vid, st in states.items():
            refs = {ref.movement_id: ref.dist_to_junction for ref in st.upcoming_junctions}
            if st.upcoming_movement_id is not None:
                refs[st.upcoming_movement_id] = st.dist_to_junction
            for mid, distance in refs.items():
                junction = network.junctions[network.movements[mid].junction_id]
                if math.isfinite(distance) and math.hypot(st.x - junction.xy[0], st.y - junction.xy[1]) <= r_comm_m:
                    starts[vid, mid] = st.s_route + distance

        # A broadcast drops the movement when the centre passes its end. Keep
        # its route origin while the rear can still occupy the swept interval.
        for (vid, mid), start in self._starts.items():
            if (vid, mid) not in starts and vid in states:
                past_end = states[vid].s_route - start - network.movements[mid].length_m
                if 0 <= past_end <= 0.5 * states[vid].L:
                    starts[vid, mid] = start
        self._starts = starts

        by_junction: dict[str, list[tuple[Movement, VehicleV2VState, float]]] = defaultdict(list)
        # Stable movement order gives each shape pair one geometry cache key.
        for (vid, mid), start in sorted(starts.items(), key=lambda item: (item[0][1], item[0][0])):
            mov, st = network.movements[mid], states[vid]
            by_junction[mov.junction_id].append((mov, st, st.s_route - start))

        entries: dict[str, float] = {}
        self._braking_entries.clear()
        for junction_id, movements in by_junction.items():
            bounds: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
            waits: list[tuple[str, str, float]] = []
            for (a, va, sa), (b, vb, sb) in combinations(movements, 2):
                if va.id == vb.id or a.from_lane_id == b.from_lane_id or a.to_lane_id == b.to_lane_id:
                    continue
                if sa < -0.5 * va.L and sb < -0.5 * vb.L:
                    continue
                zone = self._zone(network, a, b, va, vb)
                if zone is None:
                    continue
                inside_junction = (crossing_yielders is not None and va.current_movement_id == a.movement_id
                                   and vb.current_movement_id == b.movement_id)
                if inside_junction:
                    bounds[va.id][vb.id] = (zone.s_enter_a - sa, zone.s_exit_a - sa)
                    bounds[vb.id][va.id] = (zone.s_enter_b - sb, zone.s_exit_b - sb)
                if zone.s_enter_a <= sa <= zone.s_exit_a and sb < zone.s_enter_b:
                    occupant, yielder, distance = va, vb, zone.s_enter_b - sb
                elif zone.s_enter_b <= sb <= zone.s_exit_b and sa < zone.s_enter_a:
                    occupant, yielder, distance = vb, va, zone.s_enter_a - sa
                else:
                    continue
                entries[yielder.id] = min(entries.get(yielder.id, math.inf), distance)
                if inside_junction:
                    waits.append((yielder.id, occupant.id, distance))
                if crossing_yielders is not None and _already_yielding(yielder, distance):
                    crossing_yielders.setdefault(occupant.id, set()).add((junction_id, yielder.id))
            if crossing_yielders is not None and len(bounds) >= 3:
                for (entrant, front), distance in _cycle_holds(bounds, waits, entries, states, self.j_max_mps3).items():
                    entries[entrant] = min(entries.get(entrant, math.inf), distance)
                    if _already_yielding(states[entrant], distance):
                        crossing_yielders.setdefault(front, set()).add((junction_id, entrant))
            if self.yield_to_braking_entry:
                # A following car inside the junction can reach a crossing after its leader clears.
                # The lane-front arrival check below only considers the leader.
                for follower, conflicts in bounds.items():
                    st = states[follower]
                    lead = states.get(st.leader_id) if st.leader_id is not None else None
                    if lead is None or lead.current_movement_id != st.current_movement_id:
                        continue
                    for claimant, (other_entry, _) in conflicts.items():
                        entry, exit_m = bounds[claimant][follower]
                        if min(entry, other_entry) > 0 and _braking_car_arrives_first(
                            states[claimant], entry, exit_m, st, other_entry,
                        ):
                            self._braking_entries.append((claimant, entry, follower, other_entry))
        return entries

    def arrival_constraints(
        self, network: RoadNetwork, states: Mapping[str, VehicleV2VState],
        forecasts: Mapping[str, np.ndarray], timestamp: float,
        *, accelerating_forecasts: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, list[tuple[float, float | None]]]:
        """Return entry distances and deadlines. A None deadline requires room to stop."""
        # Use each vehicle's next actual movement: that is the geometry in its
        # nominal MEU rollout. A following vehicle cannot claim a time slot
        # through a vehicle ahead of it on the same approach.
        fronts: dict[str, dict[str, tuple[Movement, VehicleV2VState, float]]] = defaultdict(dict)
        ranks = {}
        for (vid, mid), start in self._starts.items():
            st = states[vid]
            if mid != st.upcoming_movement_id or vid not in forecasts:
                continue
            key = (vid, mid)
            ranks[key] = self._arrival_ranks.get(key, timestamp + st.free_eta)
            mov = network.movements[mid]
            progress = st.s_route - start
            lane_fronts = fronts[mov.junction_id]
            ahead = lane_fronts.get(mov.from_lane_id)
            if ahead is None or (-progress, vid) < (-ahead[2], ahead[1].id):
                lane_fronts[mov.from_lane_id] = (mov, st, progress)
        self._arrival_ranks = ranks

        constraints: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
        reachable = forecasts if accelerating_forecasts is None else accelerating_forecasts
        for lane_fronts in fronts.values():
            contenders = sorted(lane_fronts.values(), key=lambda item: item[0].movement_id)
            for (a, va, sa), (b, vb, sb) in combinations(contenders, 2):
                if a.to_lane_id == b.to_lane_id:
                    continue
                if sa + reachable[va.id][-1] < -0.5 * va.L or sb + reachable[vb.id][-1] < -0.5 * vb.L:
                    continue
                zone = self._zone(network, a, b, va, vb)
                if zone is None:
                    continue
                first = (va.id, zone.s_enter_a - sa, zone.s_exit_a - sa)
                second = (vb.id, zone.s_enter_b - sb, zone.s_exit_b - sb)
                if first[1] <= 0 or second[1] <= 0:
                    continue
                if (ranks[va.id, a.movement_id], va.id) > (ranks[vb.id, b.movement_id], vb.id):
                    first, second = second, first
                priority, priority_entry, priority_exit = first
                yielder, entry, exit_m = second
                waiting = _arrival_window(forecasts[yielder], entry, exit_m)
                if waiting is None:
                    continue
                nominal = _arrival_window(forecasts[priority], priority_entry, priority_exit)
                if nominal is not None and max(nominal[0], waiting[0]) <= min(nominal[1], waiting[1]):
                    constraints[yielder].append((entry, nominal[1]))
                if accelerating_forecasts is not None:
                    early = _arrival_window(accelerating_forecasts[priority], priority_entry, priority_exit)
                    # The priority vehicle can resume from a nominal stop. In that
                    # case its clearance time is unknown within the forecast.
                    late_exit = nominal[1] if nominal is not None else CROSSING_FORECAST_TIMES_S[-1]
                    if early is not None and max(early[0], waiting[0]) <= min(late_exit, waiting[1]):
                        constraints[yielder].append((entry, None))
        for claimant, entry, follower, other_entry in self._braking_entries:
            travel = forecasts.get(claimant)
            if travel is not None and travel[-1] >= entry:
                constraints[follower].append((other_entry, None))
        return dict(constraints)
