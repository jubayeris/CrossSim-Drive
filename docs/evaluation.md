# Evaluation Metrics & Integrity

All metrics are computed by `opendrivelab.evaluation.metrics` and adhere to one core rule: **missing simulator metrics are marked unavailable (`available: false`, `mean: null` in JSON, empty string in CSV), never fabricated as zero.**

## Per-Episode Metrics

| Metric | Source | Unavailable Behavior |
| :--- | :--- | :--- |
| `episode_reward` | Sum of step rewards | Always available for completed steps |
| `episode_length` | Number of executed steps | Always available |
| `route_completion` | `info["route_completion"]` (MetaDrive) | `None` on backends without route progress |
| `collision_occurred` / `collision_count` | `crash`, `crash_vehicle`, `crash_object`, `crash_building`, `crash_human`, `crash_sidewalk` | `None` if no collision keys exist |
| `off_road_occurred` / `off_road_count` | `info["out_of_road"]` | `None` if `out_of_road` is absent |
| `arrive_dest` | `info["arrive_dest"]` | `None` if absent |
| `termination_reason` | Priority order: `arrive_dest`, specific crash keys, `crash`, `out_of_road`, `max_step`, `truncated_max_steps`, `terminated_other`, `unknown` | Always populated |

## Aggregate Statistics

Across episodes, `aggregate_values()` computes:
- `count`: Number of episodes where the metric was actually observed.
- `mean`: Arithmetic mean.
- `std`: Sample standard deviation (`statistics.stdev`) for `n >= 2`, `0.0` for `n == 1`, `None` for `n == 0`.
- `min`, `max`: Observed range.
