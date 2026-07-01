#!/usr/bin/env python3
import os
import json
import math

import rospy
import tf
import actionlib

from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_srvs.srv import Empty


def yaw_to_quat(yaw):
    return math.sin(yaw * 0.5), math.cos(yaw * 0.5)


def make_goal(x, y, yaw, frame_id="map"):
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = frame_id
    goal.target_pose.header.stamp = rospy.Time.now()

    goal.target_pose.pose.position.x = float(x)
    goal.target_pose.pose.position.y = float(y)
    goal.target_pose.pose.position.z = 0.0

    qz, qw = yaw_to_quat(float(yaw))
    goal.target_pose.pose.orientation.z = qz
    goal.target_pose.pose.orientation.w = qw

    return goal


def dist2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def dist(a, b):
    return math.sqrt(dist2(a, b))


def yaw_between(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


class WaypointExecutor:
    def __init__(self):
        self.planning_json = rospy.get_param(
            "~planning_json",
            os.path.expanduser(
                "~/fetch_ws/src/fetch_semantic_nav/config/planning_results/soccer_safe015_selected_result.json"
            )
        )

        self.waypoint_spacing = float(rospy.get_param("~waypoint_spacing", 0.55))
        self.min_first_waypoint_dist = float(rospy.get_param("~min_first_waypoint_dist", 0.45))
        self.move_base_timeout = float(rospy.get_param("~move_base_timeout", 120.0))

        with open(self.planning_json, "r") as f:
            self.plan = json.load(f)

        self.path_xy = [tuple(p) for p in self.plan["affordance_path_xy"]]

        self.goal_pose = self.plan["goal_pose_map"]
        self.final_goal_xy = (
            float(self.goal_pose["x"]),
            float(self.goal_pose["y"])
        )
        self.final_goal_yaw = float(self.goal_pose["yaw"])

        self.tf_listener = tf.TransformListener()

        rospy.loginfo("Loaded planning json: %s", self.planning_json)
        rospy.loginfo("Path points: %d", len(self.path_xy))
        rospy.loginfo("waypoint_spacing: %.3f m", self.waypoint_spacing)

    def get_robot_xy(self):
        rospy.loginfo("Waiting for TF map -> base_link...")
        self.tf_listener.waitForTransform(
            "map",
            "base_link",
            rospy.Time(0),
            rospy.Duration(5.0)
        )

        trans, rot = self.tf_listener.lookupTransform(
            "map",
            "base_link",
            rospy.Time(0)
        )

        return (float(trans[0]), float(trans[1]))

    def nearest_path_index(self, robot_xy):
        best_i = 0
        best_d2 = None

        for i, p in enumerate(self.path_xy):
            d2 = dist2(robot_xy, p)
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_i = i

        return best_i, math.sqrt(best_d2)

    def build_waypoints(self, robot_xy, start_i):
        waypoints = []

        last_selected = robot_xy
        accum = 0.0

        for i in range(start_i + 1, len(self.path_xy)):
            p_prev = self.path_xy[i - 1]
            p_cur = self.path_xy[i]

            accum += dist(p_prev, p_cur)

            if accum >= self.waypoint_spacing and dist(robot_xy, p_cur) >= self.min_first_waypoint_dist:
                waypoints.append(p_cur)
                last_selected = p_cur
                accum = 0.0

        # 最终一定加入真正 goal，避免只走到路径末端附近
        if len(waypoints) == 0 or dist(waypoints[-1], self.final_goal_xy) > 0.20:
            waypoints.append(self.final_goal_xy)

        return waypoints

    def clear_costmaps(self):
        try:
            rospy.wait_for_service("/move_base/clear_costmaps", timeout=5.0)
            clear_srv = rospy.ServiceProxy("/move_base/clear_costmaps", Empty)
            clear_srv()
            rospy.loginfo("Called /move_base/clear_costmaps")
        except Exception as e:
            rospy.logwarn("Failed to clear costmaps: %s", str(e))

    def send_move_base_goal(self, x, y, yaw, label):
        self.clear_costmaps()

        client = actionlib.SimpleActionClient("move_base", MoveBaseAction)

        rospy.loginfo("Waiting for move_base...")
        client.wait_for_server()

        goal = make_goal(x, y, yaw)

        rospy.loginfo(
            "Sending %s: x=%.3f, y=%.3f, yaw=%.3f",
            label,
            x,
            y,
            yaw
        )

        client.send_goal(goal)

        finished = client.wait_for_result(rospy.Duration(self.move_base_timeout))

        if not finished:
            rospy.logwarn("%s timeout. Cancelling.", label)
            client.cancel_goal()
            return False

        state = client.get_state()
        rospy.loginfo("%s move_base state: %s", label, state)

        return state == 3

    def run(self):
        robot_xy = self.get_robot_xy()
        nearest_i, nearest_d = self.nearest_path_index(robot_xy)

        rospy.loginfo("Current robot xy: %.3f %.3f", robot_xy[0], robot_xy[1])
        rospy.loginfo("Nearest path index: %d, distance: %.3f m", nearest_i, nearest_d)

        waypoints = self.build_waypoints(robot_xy, nearest_i)

        rospy.loginfo("Generated %d waypoints.", len(waypoints))

        for i, wp in enumerate(waypoints):
            if i < len(waypoints) - 1:
                yaw = yaw_between(wp, waypoints[i + 1])
            else:
                yaw = self.final_goal_yaw

            label = "waypoint_{:02d}_of_{:02d}".format(i + 1, len(waypoints))

            ok = self.send_move_base_goal(
                wp[0],
                wp[1],
                yaw,
                label
            )

            if not ok:
                rospy.logwarn("Failed at %s. Stop waypoint execution.", label)
                return

        rospy.loginfo("All waypoints reached.")


def main():
    rospy.init_node("fetch_soccer_safe015_waypoint_executor")
    node = WaypointExecutor()
    node.run()


if __name__ == "__main__":
    main()
