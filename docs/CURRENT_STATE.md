# Lower-delay controller research

As of December 3, 2026, the opt-in `neural_dbn_meu_early_yield` planner lowers
mean delay by 18.9% across 24 matched simulations. Berlin remains the main
open issue. All five municipal traffic windows ran faster, but distinct
colliding pairs increased from nine to thirteen.

## What changed

The controller uses the original v2.2 neural network weights. When the stock
maximum expected utility (MEU) planner predicts negligible collision risk,
the new planner can choose an acceleration that makes more progress at the
same or lower predicted risk. At crossings, it checks the space swept by the
vehicles and whether their predicted arrival times overlap. An approaching
vehicle yields while it can still stop, and a vehicle already crossing can
finish when the other is yielding. The final change extends this check to a
car following a leader through the junction.

## Matched results

The baseline is stock `neural_dbn_meu` from the original checkout
(`e309802`). The evaluated early-yield implementation is `17cd559`. Both
controllers used the same weights, routes, release times and vehicle
specifications. Each trip contributes once to its group's mean and p95.
Collision counts are distinct vehicle pairs per episode.

| Simulated traffic | Trips | Mean delay, stock → early yield | P95 delay, stock → early yield | Colliding pairs |
| --- | ---: | ---: | ---: | ---: |
| Nine historical short-block grid seeds | 1,013 | 9.07 → 7.51 s | 24.07 → 20.80 s | 34 → 12 |
| Three held-out short-block seeds | 318 | 5.93 → 4.23 s | 14.34 → 10.35 s | 1 → 0 |
| Short-block 5024, used to develop the fix | 113 | 14.70 → 8.72 s | 43.08 → 26.14 s | 13 → 0 |
| Passenger and mixed-fleet feeder runs | 440 | 5.98 → 5.21 s | 13.65 → 11.97 s | 0 → 0 |
| Five Berlin demand windows | 499 | 8.16 → 7.05 s | 18.63 → 16.04 s | 9 → 13 |
| **All 24 simulations** | **2,383** | **8.16 → 6.61 s** | **21.49 → 17.91 s** | **57 → 25** |

Mean delay fell in 23 of 24 simulations. Both controllers finished the same
2,381 trips. The two unfinished Berlin trips contribute their accrued delay
at the 420 s cutoff, a lower bound on final delay. Feeder delay starts at
release from the external signal. Berlin is the only municipal network in
this comparison. [Figures and results](RESULTS.md#trip-delay-and-collisions-from-the-original-checkout-to-early-yielding) · [Per-episode data and model hashes](experiments/stock-vs-early-yield.json)

## What the last change achieved

On seed 5024, car 66 had 3.49 m to the crossing and needed 3.30 m to stop at
96.1 s. Easing off at that tick let car 73 clear with a minimum sampled gap
of 7.6 cm. Compared with the preceding crossing rule, all 113 trips still
finished, collisions fell from three pairs to zero, and mean delay rose
from 8.64 to 8.72 s. All 318 individual delays on held-out seeds 5002, 5006
and 5015 matched the preceding rule. Their speedup over stock came from the
earlier changes. [Paired intervention and replay trace](experiments/early-yield.json)

## Open question

Eight of Berlin's nine newly colliding pairs were merges. Five original
pairs cleared. The biggest increase was in W3, from one pair to three.
The next experiment is to trace those merges, locate the last tick when a
vehicle could still yield, and compare any candidate with both stock and
early yield on the same demand. Retain trip completion and p95 alongside
mean delay so a blocked queue remains visible.

## Reproduce the 5024 comparison

With the project dependencies installed, run these commands from the
repository root. Each benchmark writes both layouts; compare the
`episodes.short_block` entries in the two output files.

```sh
python -m nextgen.eval.short_block --arm neural_dbn_meu --seeds 5024 --arrival-rate 1.2 --duration-s 90 --max-time-s 420 --workers 1 --dbn-checkpoint checkpoints/v2.2/dbn_updater_v22.pt --policy-checkpoint checkpoints/v2.2/weaving_policy_v22.pt --output outputs/5024-stock.json
python -m nextgen.eval.short_block --arm neural_dbn_meu_early_yield --seeds 5024 --arrival-rate 1.2 --duration-s 90 --max-time-s 420 --workers 1 --dbn-checkpoint checkpoints/v2.2/dbn_updater_v22.pt --policy-checkpoint checkpoints/v2.2/weaving_policy_v22.pt --output outputs/5024-early-yield.json
python -m nextgen.viz.matched_delay_figures --output-dir outputs/figures
```

The last command regenerates Figures 5–7 from the checked-in measurements.
