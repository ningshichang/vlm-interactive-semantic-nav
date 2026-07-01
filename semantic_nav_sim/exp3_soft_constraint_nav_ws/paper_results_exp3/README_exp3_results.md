# Experiment 3 Results: Path-centered Corridor Soft-constrained Interactive Navigation

## Method

Experiment 3 uses clearance-aware weighted A*, cost-aware shortcut, constrained gradient smoothing, and a path-centered safety corridor. The selected trajectory is generated offline and executed by a fixed path follower without online replanning.

## Key Planning Result

- Selected strategy: `interaction`
- Selected reason: `interaction_total_cost < detour_total_cost`
- Detour total cost: `22.904835616680508`
- Interaction total cost: `16.921933340533`
- Interaction cost: `5.0`
- Interaction crosses movable: `True`
- Interaction movable hit count: `33`

## Execution Result

- Reached goal: `True`
- Stopped by tracking error: `False`
- Execution duration: `117.29899999999998` seconds
- Max tracking error: `0.12153943408116014` m
- Mean tracking error: `0.053302276331098235` m
- Max linear command: `0.19999999998883125` m/s
- Mean linear command: `0.1261646969295072` m/s

## Exported Files

- `figures/fig_exp3_path_centered_corridor_comparison.png`
- `figures/fig_exp3_detour_soft_costmap.png`
- `figures/fig_exp3_interaction_soft_costmap.png`
- `tables/exp3_summary.csv`
- `tables/exp3_cost_sweep.csv`
- `logs/fixed_path_execution_log.csv`
- `configs/selected_path_with_speed.yaml`
- `configs/exp3_path_centered_corridor_result.json`

## Important Execution Policy

The robot follows the offline selected path only. The follower does not call `move_base`, does not run a global planner, and does not perform online replanning. If the tracking error becomes too large, the robot stops and reports an error.
