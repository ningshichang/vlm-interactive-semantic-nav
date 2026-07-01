#!/usr/bin/env python3
import os
import re
import json
import math

import rospy
import actionlib

from geometry_msgs.msg import Twist, Point
from visualization_msgs.msg import Marker, MarkerArray
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal


def yaw_to_quat(yaw):
    qz = math.sin(yaw * 0.5)
    qw = math.cos(yaw * 0.5)
    return qz, qw


def make_move_base_goal(x, y, yaw, frame_id="map"):
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = frame_id
    goal.target_pose.header.stamp = rospy.Time.now()

    goal.target_pose.pose.position.x = x
    goal.target_pose.pose.position.y = y
    goal.target_pose.pose.position.z = 0.0

    qz, qw = yaw_to_quat(yaw)
    goal.target_pose.pose.orientation.z = qz
    goal.target_pose.pose.orientation.w = qw

    return goal


class FetchSoccerAffordanceExecutor:
    def __init__(self):
        self.planning_json = rospy.get_param(
            "~planning_json",
            os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/planning_results/soccer_safe010_selected_result.json")
        )

        self.mode = rospy.get_param("~mode", "dry_run")

        self.push_speed = float(rospy.get_param("~push_speed", 0.10))
        self.push_duration = float(rospy.get_param("~push_duration", 6.0))
        self.send_final_goal_after_push = bool(rospy.get_param("~send_final_goal_after_push", True))

        with open(self.planning_json, "r") as f:
            self.plan = json.load(f)

        self.start_pose = self.plan["start_pose_map"]
        self.goal_pose = self.plan["goal_pose_map"]

        self.start_xy = (
            float(self.start_pose["x"]),
            float(self.start_pose["y"])
        )

        self.goal_xy = (
            float(self.goal_pose["x"]),
            float(self.goal_pose["y"])
        )

        self.goal_yaw = float(self.goal_pose["yaw"])

        self.ball_xy = tuple(self.plan["ball_center_xy"])
        self.pre_push_xy = tuple(self.plan["pre_push_xy"])
        self.after_push_xy = tuple(self.plan["after_push_xy"])
        self.push_yaw = float(self.plan["push_yaw"])

        self.affordance_path_xy = [
            tuple(p) for p in self.plan.get("affordance_path_xy", [])
        ]

        if len(self.affordance_path_xy) < 2:
            raise RuntimeError(
                "planning_json does not contain affordance_path_xy. "
                "Run export_safe_path_for_executor.py first."
            )

        self.marker_pub = rospy.Publisher(
            "/soccer_affordance_demo/markers",
            MarkerArray,
            queue_size=1,
            latch=True
        )

        self.cmd_pub = rospy.Publisher(
            "/cmd_vel",
            Twist,
            queue_size=1
        )

        rospy.loginfo("Loaded selected safe planning result: %s", self.planning_json)
        rospy.loginfo("Mode: %s", self.mode)
        rospy.loginfo("Safety margin: %s", self.plan.get("safety_margin_m", "unknown"))
        rospy.loginfo("Affordance crosses movable: %s", self.plan.get("affordance_crosses_movable", "unknown"))
        rospy.loginfo("Crossed object ids: %s", self.plan.get("affordance_cross_object_ids", []))

        rospy.loginfo("Path points: %d", len(self.affordance_path_xy))
        rospy.loginfo("start_xy    = (%.3f, %.3f)", self.start_xy[0], self.start_xy[1])
        rospy.loginfo("goal_xy     = (%.3f, %.3f)", self.goal_xy[0], self.goal_xy[1])
        rospy.loginfo("ball_xy     = (%.3f, %.3f)", self.ball_xy[0], self.ball_xy[1])
        rospy.loginfo("pre_push_xy = (%.3f, %.3f)", self.pre_push_xy[0], self.pre_push_xy[1])
        rospy.loginfo("after_push_xy = (%.3f, %.3f)", self.after_push_xy[0], self.after_push_xy[1])
        rospy.loginfo("push_yaw = %.3f rad", self.push_yaw)

    def make_sphere(self, marker_id, x, y, r, g, b, scale=0.25):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = rospy.Time.now()
        m.ns = "soccer_affordance_points"
        m.id = marker_id
        m.type = Marker.SPHERE
        m.action = Marker.ADD

        m.pose.position.x = x
        m.pose.position.y = y
        m.pose.position.z = 0.12
        m.pose.orientation.w = 1.0

        m.scale.x = scale
        m.scale.y = scale
        m.scale.z = scale

        m.color.r = r
        m.color.g = g
        m.color.b = b
        m.color.a = 0.95

        return m

    def make_text(self, marker_id, x, y, text):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = rospy.Time.now()
        m.ns = "soccer_affordance_text"
        m.id = marker_id
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD

        m.pose.position.x = x
        m.pose.position.y = y
        m.pose.position.z = 0.55
        m.pose.orientation.w = 1.0

        m.scale.z = 0.25

        m.color.r = 1.0
        m.color.g = 1.0
        m.color.b = 1.0
        m.color.a = 1.0

        m.text = text
        return m

    def make_line(self, marker_id, pts, r, g, b, width=0.05, ns="soccer_affordance_lines"):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = rospy.Time.now()
        m.ns = ns
        m.id = marker_id
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD

        m.scale.x = width

        m.color.r = r
        m.color.g = g
        m.color.b = b
        m.color.a = 0.95

        for x, y in pts:
            p = Point()
            p.x = x
            p.y = y
            p.z = 0.10
            m.points.append(p)

        return m

    def publish_markers(self):
        arr = MarkerArray()

        arr.markers.append(self.make_sphere(0, self.start_xy[0], self.start_xy[1], 1.0, 1.0, 0.0, 0.25))
        arr.markers.append(self.make_sphere(1, self.goal_xy[0], self.goal_xy[1], 0.0, 1.0, 1.0, 0.25))
        arr.markers.append(self.make_sphere(2, self.ball_xy[0], self.ball_xy[1], 0.0, 1.0, 0.0, 0.35))
        arr.markers.append(self.make_sphere(3, self.pre_push_xy[0], self.pre_push_xy[1], 1.0, 0.45, 0.0, 0.25))
        arr.markers.append(self.make_sphere(4, self.after_push_xy[0], self.after_push_xy[1], 0.4, 0.4, 1.0, 0.25))

        arr.markers.append(self.make_text(10, self.start_xy[0], self.start_xy[1], "start"))
        arr.markers.append(self.make_text(11, self.goal_xy[0], self.goal_xy[1], "goal"))
        arr.markers.append(self.make_text(12, self.ball_xy[0], self.ball_xy[1], "movable ball"))
        arr.markers.append(self.make_text(13, self.pre_push_xy[0], self.pre_push_xy[1], "pre-push"))
        arr.markers.append(self.make_text(14, self.after_push_xy[0], self.after_push_xy[1], "through direction"))

        # 真实 safe010 affordance path：会绕开家具障碍
        arr.markers.append(
            self.make_line(
                20,
                self.affordance_path_xy,
                0.0,
                0.45,
                1.0,
                width=0.045,
                ns="safe010_affordance_path"
            )
        )

        # 推球通过段：只是短距离通过 movable 区域，不代表完整全局路径
        arr.markers.append(
            self.make_line(
                21,
                [self.pre_push_xy, self.ball_xy, self.after_push_xy],
                1.0,
                0.45,
                0.0,
                width=0.07,
                ns="through_movable_segment"
            )
        )

        self.marker_pub.publish(arr)

    def send_move_base_goal(self, x, y, yaw, label):
        rospy.loginfo("Waiting for move_base action server...")
        client = actionlib.SimpleActionClient("move_base", MoveBaseAction)
        client.wait_for_server()

        goal = make_move_base_goal(x, y, yaw)

        rospy.loginfo("Sending %s goal: x=%.3f, y=%.3f, yaw=%.3f", label, x, y, yaw)
        client.send_goal(goal)

        finished = client.wait_for_result(rospy.Duration(180.0))

        if not finished:
            rospy.logwarn("move_base timeout for %s. Cancelling goal.", label)
            client.cancel_goal()
            return False

        state = client.get_state()
        rospy.loginfo("move_base result for %s: state=%s", label, state)

        return state == 3

    def open_loop_push(self):
        rospy.loginfo("Open-loop through-movable behavior.")
        rospy.loginfo("push_speed=%.3f, push_duration=%.3f", self.push_speed, self.push_duration)

        twist = Twist()
        twist.linear.x = self.push_speed
        twist.angular.z = 0.0

        rate = rospy.Rate(20)
        t0 = rospy.Time.now().to_sec()

        while not rospy.is_shutdown():
            if rospy.Time.now().to_sec() - t0 > self.push_duration:
                break

            self.cmd_pub.publish(twist)
            rate.sleep()

        stop = Twist()
        for _ in range(10):
            self.cmd_pub.publish(stop)
            rate.sleep()

        rospy.loginfo("Open-loop push finished.")

    def run(self):
        self.publish_markers()

        if self.mode == "dry_run":
            rospy.loginfo("Dry run: publish markers only.")
            rate = rospy.Rate(1)
            while not rospy.is_shutdown():
                self.publish_markers()
                rate.sleep()
            return

        if self.mode == "execute":
            rospy.loginfo("Execute mode.")

            ok = self.send_move_base_goal(
                self.pre_push_xy[0],
                self.pre_push_xy[1],
                self.push_yaw,
                "pre_push"
            )

            if not ok:
                rospy.logwarn("Failed to reach pre-push pose. Stop.")
                return

            self.open_loop_push()

            if self.send_final_goal_after_push:
                self.send_move_base_goal(
                    self.goal_xy[0],
                    self.goal_xy[1],
                    self.goal_yaw,
                    "final_goal"
                )

            return

        rospy.logwarn("Unknown mode: %s", self.mode)


def main():
    rospy.init_node("fetch_soccer_affordance_executor")
    node = FetchSoccerAffordanceExecutor()
    node.run()


if __name__ == "__main__":
    main()
