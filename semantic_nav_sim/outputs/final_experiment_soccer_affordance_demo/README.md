# Soccer Affordance Planning Demo

This experiment validates an affordance-aware semantic navigation pipeline in a Gazebo Fetch environment.

## Environment

- Robot: Fetch mobile manipulator
- Simulator: Gazebo Classic + ROS Noetic
- Scene: Small House + semantic furniture + pushable soccer ball
- Map source: RGB-D fusion + Gazebo ground-truth pose
- Final map resolution: 0.05 m/cell

## Semantic Object

The soccer ball was detected from RGB-D observations using YOLO-World and projected into a 3D object map. Because several nearby detections were duplicate or misclassified detections of the same soccer ball, the following objects were merged into one soccer object:

- id=247, label=ball
- id=375, label=stool
- id=286, label=chair
- id=287, label=sofa

The merged object is treated as:

- semantic label: ball
- affordance label: movable

## Affordance Map

The final affordance classes are:

- free: normal traversable space
- obstacle: fixed obstacles
- movable: soccer ball region
- unknown: unused in this experiment

Final affordance map statistics:

- free cells: 66688
- movable cells: 192
- obstacle cells: 32072
- movable area: 0.48 m²

## Planning Comparison

Two planners were compared:

1. Baseline planner:
   - treats movable objects as fixed obstacles
   - result: avoids the soccer ball and takes a long detour

2. Affordance-aware planner:
   - allows crossing movable objects with an interaction cost
   - result: crosses the soccer ball region and generates an interaction opportunity

Planning result:

- baseline success: true
- baseline path length: 324 cells
- baseline crosses movable: false
- affordance success: true
- affordance path length: 25 cells
- affordance crosses movable: true
- crossed movable cells: 13

## Conclusion

The result shows that the affordance-aware semantic map enables the robot to distinguish between fixed obstacles and movable objects. Instead of always avoiding obstacles, the planner can choose to interact with a movable object when it leads to a shorter or more feasible path.
