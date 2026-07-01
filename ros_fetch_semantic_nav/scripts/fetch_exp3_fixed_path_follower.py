#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
fetch_exp3_fixed_path_follower.py

实验三固定路径跟踪器。

用途：
  读取 Experiment 3 生成的 selected_path_with_speed.yaml，
  让 Fetch 在 Gazebo 中严格跟踪这条固定路径。

重要原则：
  1. 不调用 move_base。
  2. 不运行全局重规划。
  3. 不修改 selected_path。
  4. 只根据离线生成的 waypoint 发布 /cmd_vel。
  5. 如果偏离路径中心线过大，立即停止并报错。

输入：
  selected_path_with_speed.yaml

订阅：
  /gazebo/model_states

发布：
  /cmd_vel

路径文件中每个 waypoint 包含：
  x, y, yaw
  target_speed
  speed_zone
  corridor_radius_m
"""

import os
import csv
import yaml
import math
import rospy

from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelStates


def yaw_from_quaternion(q):
    """
    quaternion -> yaw
    """
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def dist2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class FixedPathFollower:
    def __init__(self):
        self.path_yaml = rospy.get_param(
            "~path_yaml",
            "/home/nsc/concept-graphs/semantic_nav_sim/exp3_soft_constraint_nav_ws/outputs/exp3_path_centered_corridor/selected_path_with_speed.yaml"
        )

        self.robot_model_name = rospy.get_param("~robot_model_name", "fetch")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")

        self.rate_hz = float(rospy.get_param("~rate_hz", 20.0))

        # Pure pursuit 参数
        self.lookahead_min = float(rospy.get_param("~lookahead_min", 0.35))
        self.lookahead_gain = float(rospy.get_param("~lookahead_gain", 1.2))

        self.k_ang = float(rospy.get_param("~k_ang", 1.8))
        self.max_angular_speed = float(rospy.get_param("~max_angular_speed", 0.65))
        self.max_linear_speed = float(rospy.get_param("~max_linear_speed", 0.22))

        # 到终点判断
        self.goal_tolerance = float(rospy.get_param("~goal_tolerance", 0.18))

        # 偏离路径中心线容忍余量
        self.tracking_error_margin = float(rospy.get_param("~tracking_error_margin", 0.08))

        # 如果角度偏差太大，降低线速度
        self.slowdown_angle = float(rospy.get_param("~slowdown_angle", 0.8))

        # 是否保存执行轨迹
        self.log_csv = rospy.get_param(
            "~log_csv",
            "/home/nsc/concept-graphs/semantic_nav_sim/exp3_soft_constraint_nav_ws/outputs/exp3_path_centered_corridor/fixed_path_execution_log.csv"
        )

        self.pose_ready = False
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0

        self.current_index = 0
        self.finished = False
        self.stopped_by_error = False

        self.load_path()

        self.cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        self.model_sub = rospy.Subscriber(
            "/gazebo/model_states",
            ModelStates,
            self.model_states_cb,
            queue_size=1
        )

        self.log_file = None
        self.log_writer = None
        self.open_log()

        rospy.loginfo("Exp3 fixed path follower initialized.")
        rospy.loginfo("Path yaml: %s", self.path_yaml)
        rospy.loginfo("Robot model name: %s", self.robot_model_name)
        rospy.loginfo("Waypoints: %d", len(self.waypoints))
        rospy.loginfo("Execution policy: no online replanning, fixed waypoint tracking only.")

    def load_path(self):
        if not os.path.exists(self.path_yaml):
            raise RuntimeError("Path yaml does not exist: %s" % self.path_yaml)

        data = yaml.safe_load(open(self.path_yaml, "r"))

        if "waypoints" not in data:
            raise RuntimeError("No waypoints found in path yaml.")

        self.selected_strategy = data.get("selected_strategy", "unknown")
        self.execution_policy = data.get("execution_policy", {})

        self.waypoints = []

        for wp in data["waypoints"]:
            self.waypoints.append({
                "index": int(wp.get("index", len(self.waypoints))),
                "x": float(wp["x"]),
                "y": float(wp["y"]),
                "yaw": float(wp.get("yaw", 0.0)),
                "target_speed": float(wp.get("target_speed", 0.15)),
                "speed_zone": str(wp.get("speed_zone", "unknown")),
                "corridor_radius_m": float(wp.get("corridor_radius_m", 0.20))
            })

        if len(self.waypoints) < 2:
            raise RuntimeError("Need at least two waypoints.")

        allow_replan = self.execution_policy.get("allow_online_replanning", None)
        allow_move_base = self.execution_policy.get("allow_move_base_global_replanning", None)

        if allow_replan is not False:
            rospy.logwarn("Path yaml does not explicitly disable online replanning.")

        if allow_move_base is not False:
            rospy.logwarn("Path yaml does not explicitly disable move_base global replanning.")

    def open_log(self):
        log_dir = os.path.dirname(self.log_csv)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self.log_file = open(self.log_csv, "w", newline="")
        self.log_writer = csv.DictWriter(
            self.log_file,
            fieldnames=[
                "time",
                "x",
                "y",
                "yaw",
                "current_index",
                "target_index",
                "target_speed",
                "speed_zone",
                "tracking_error",
                "corridor_radius",
                "linear_cmd",
                "angular_cmd",
                "status"
            ]
        )
        self.log_writer.writeheader()

    def model_states_cb(self, msg):
        if self.robot_model_name not in msg.name:
            if not self.pose_ready:
                rospy.logwarn_throttle(
                    2.0,
                    "Robot model '%s' not found in /gazebo/model_states. Available: %s",
                    self.robot_model_name,
                    list(msg.name)
                )
            return

        idx = msg.name.index(self.robot_model_name)
        pose = msg.pose[idx]

        self.robot_x = pose.position.x
        self.robot_y = pose.position.y
        self.robot_yaw = yaw_from_quaternion(pose.orientation)
        self.pose_ready = True

    def stop_robot(self):
        cmd = Twist()
        self.cmd_pub.publish(cmd)

    def find_closest_index(self):
        """
        从 current_index 附近往后找最近点，保证索引基本单调前进。
        """
        robot_p = (self.robot_x, self.robot_y)

        start = max(0, self.current_index - 3)
        end = min(len(self.waypoints), self.current_index + 25)

        best_i = self.current_index
        best_d = float("inf")

        for i in range(start, end):
            wp = self.waypoints[i]
            d = dist2d(robot_p, (wp["x"], wp["y"]))

            if d < best_d:
                best_d = d
                best_i = i

        if best_i > self.current_index:
            self.current_index = best_i

        return best_i, best_d

    def find_target_index(self, closest_i):
        """
        根据 lookahead 距离选择前方目标点。
        """
        closest_wp = self.waypoints[closest_i]
        base_speed = closest_wp["target_speed"]

        lookahead = max(self.lookahead_min, self.lookahead_gain * base_speed)

        acc = 0.0
        prev = closest_i

        for j in range(closest_i + 1, len(self.waypoints)):
            p0 = self.waypoints[prev]
            p1 = self.waypoints[j]

            acc += math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"])

            if acc >= lookahead:
                return j

            prev = j

        return len(self.waypoints) - 1

    def compute_cmd(self):
        closest_i, tracking_error = self.find_closest_index()
        closest_wp = self.waypoints[closest_i]

        corridor_radius = closest_wp["corridor_radius_m"]
        allowed_error = corridor_radius + self.tracking_error_margin

        if tracking_error > allowed_error:
            self.stopped_by_error = True
            rospy.logerr(
                "Tracking error too large. error=%.3f, allowed=%.3f, closest_index=%d. Stop.",
                tracking_error,
                allowed_error,
                closest_i
            )
            return Twist(), closest_i, closest_i, tracking_error, "tracking_error_stop"

        goal_wp = self.waypoints[-1]
        dist_to_goal = math.hypot(goal_wp["x"] - self.robot_x, goal_wp["y"] - self.robot_y)

        if dist_to_goal < self.goal_tolerance:
            self.finished = True
            rospy.loginfo("Reached final goal. dist_to_goal=%.3f", dist_to_goal)
            return Twist(), closest_i, len(self.waypoints) - 1, tracking_error, "finished"

        target_i = self.find_target_index(closest_i)
        target_wp = self.waypoints[target_i]

        dx = target_wp["x"] - self.robot_x
        dy = target_wp["y"] - self.robot_y

        target_angle = math.atan2(dy, dx)
        angle_error = normalize_angle(target_angle - self.robot_yaw)

        target_speed = closest_wp["target_speed"]
        target_speed = min(target_speed, self.max_linear_speed)

        # 如果朝向误差太大，降低线速度，避免转弯时冲出去。
        angle_abs = abs(angle_error)

        if angle_abs > self.slowdown_angle:
            linear = 0.0
        else:
            linear = target_speed * max(0.25, math.cos(angle_error))

        angular = self.k_ang * angle_error
        angular = max(-self.max_angular_speed, min(self.max_angular_speed, angular))

        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular

        return cmd, closest_i, target_i, tracking_error, "tracking"

    def write_log(self, closest_i, target_i, tracking_error, cmd, status):
        if self.log_writer is None:
            return

        wp = self.waypoints[closest_i]

        self.log_writer.writerow({
            "time": rospy.Time.now().to_sec(),
            "x": self.robot_x,
            "y": self.robot_y,
            "yaw": self.robot_yaw,
            "current_index": closest_i,
            "target_index": target_i,
            "target_speed": wp["target_speed"],
            "speed_zone": wp["speed_zone"],
            "tracking_error": tracking_error,
            "corridor_radius": wp["corridor_radius_m"],
            "linear_cmd": cmd.linear.x,
            "angular_cmd": cmd.angular.z,
            "status": status
        })

        self.log_file.flush()

    def run(self):
        rate = rospy.Rate(self.rate_hz)

        rospy.loginfo("Waiting for /gazebo/model_states pose...")

        while not rospy.is_shutdown() and not self.pose_ready:
            self.stop_robot()
            rate.sleep()

        rospy.loginfo("Pose received. Start fixed path tracking.")
        rospy.loginfo("Selected strategy: %s", self.selected_strategy)

        while not rospy.is_shutdown():
            if self.finished or self.stopped_by_error:
                self.stop_robot()
                break

            cmd, closest_i, target_i, tracking_error, status = self.compute_cmd()

            self.cmd_pub.publish(cmd)
            self.write_log(closest_i, target_i, tracking_error, cmd, status)

            wp = self.waypoints[closest_i]

            rospy.loginfo_throttle(
                1.0,
                "idx=%d target=%d zone=%s v=%.2f err=%.3f/%.3f cmd=(%.2f, %.2f)",
                closest_i,
                target_i,
                wp["speed_zone"],
                wp["target_speed"],
                tracking_error,
                wp["corridor_radius_m"] + self.tracking_error_margin,
                cmd.linear.x,
                cmd.angular.z
            )

            rate.sleep()

        self.stop_robot()

        if self.log_file is not None:
            self.log_file.close()

        rospy.loginfo("Fixed path follower stopped.")


def main():
    rospy.init_node("fetch_exp3_fixed_path_follower")

    follower = FixedPathFollower()

    try:
        follower.run()
    except rospy.ROSInterruptException:
        follower.stop_robot()
    except Exception as e:
        rospy.logerr("Fixed path follower error: %s", str(e))
        follower.stop_robot()
        raise


if __name__ == "__main__":
    main()
