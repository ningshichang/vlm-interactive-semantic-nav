# Experiment 1: Feature-based Open-Vocabulary 2D VLMap

## Purpose

This experiment builds a 2D open-vocabulary feature map from RGB-D observations and camera poses. After building the map once, different language queries are used to retrieve semantic regions from the same feature map and generate navigation goal points near the queried regions.

## Map construction

The map is represented by:

- `vlmap_2d_features.npy`: H x W x D CLIP visual-language feature grid.
- `vlmap_2d_weights.npy`: H x W observation weight map.
- `coverage_overlay.png`: visual coverage of fused features.

## Metadata

- CLIP model: `ViT-B/32`
- Feature dimension: `512`
- Frames used: `360`
- Frame stride: `10`
- Map shape H,W: `[248, 399]`
- Resolution: `0.05` m/cell
- Observed cells: `68806`
- Observed cell ratio: `0.6953472390654054`

## Queries

The following queries were evaluated from the same feature map:

- `doorway`
- `table`
- `chair`
- `soccer ball`

## Output figures

- `figures/fig_exp1_feature_coverage.png`: feature coverage map.
- `figures/fig_exp1_query_heatmap_overview.png`: query-specific similarity heatmaps.
- `figures/fig_exp1_query_clean_overview.png`: clean query results with selected semantic regions and goals.
- `figures/queries/*_clean_goal.png`: individual clean results.
- `tables/exp1_query_results.csv`: numerical summary of retrieved regions and generated goals.

## Interpretation

The colored heatmap figures show query-specific CLIP similarity over the 2D feature map. The clean figures show the final selected semantic component and the generated goal point. The goal is constrained to be in free space, at a safe distance from obstacles, and near the retrieved semantic region.
