#!/usr/bin/env python3
import os
import json
import math

import rospy
import actionlib

from geometry_msgs.msg import Twist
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


class StepExecutor:
    def __init__(self):
        self.planning_json = rospy.get_param(
            "~planning_json",
            os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/planning_results/soccer_safe015_selected_result.json")
        )

        self.step = rospy.get_param("~step", "pre_push")

        self.push_speed = float(rospy.get_param("~push_speed", 0.08))
        self.push_duration = float(rospy.get_param("~push_duration", 3.0))

        self.move_base_timeout = float(rospy.get_param("~move_base_timeout", 180.0))

        with open(self.planning_json, "r") as f:
            self.plan = json.load(f)

        self.pre_push_xy = self.plan["pre_push_xy"]
        self.after_push_xy = self.plan["after_push_xy"]
        self.push_yaw = float(self.plan["push_yaw"])

        self.goal_pose = self.plan["goal_pose_map"]
        self.goal_xy = [float(self.goal_pose["x"]), float(self.goal_pose["y"])]
        self.goal_yaw = float(self.goal_pose["yaw"])

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)

        rospy.loginfo("Loaded planning json: %s", self.planning_json)
        rospy.loginfo("Step: %s", self.step)
        rospy.loginfo("pre_push_xy: %.3f %.3f", self.pre_push_xy[0], self.pre_push_xy[1])
        rospy.loginfo("after_push_xy: %.3f %.3f", self.after_push_xy[0], self.after_push_xy[1])
        rospy.loginfo("goal_xy: %.3f %.3f", self.goal_xy[0], self.goal_xy[1])
        rospy.loginfo("push_yaw: %.3f", self.push_yaw)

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

        rospy.loginfo("Sending %s goal: x=%.3f, y=%.3f, yaw=%.3f", label, x, y, yaw)
        client.send_goal(goal)

        finished = client.wait_for_result(rospy.Duration(self.move_base_timeout))

        if not finished:
            rospy.logwarn("%s goal timeout. Cancelling.", label)
            client.cancel_goal()
            return False

        state = client.get_state()
        rospy.loginfo("%s move_base state: %s", label, state)

        return state == 3

    def stop_robot(self):
        stop = Twist()
        rate = rospy.Rate(20)

        for _ in range(20):
            self.cmd_pub.publish(stop)
            rate.sleep()

    def push_forward(self):
        rospy.loginfo(
            "Open-loop push: speed=%.3f m/s, duration=%.3f s",
            self.push_speed,
            self.push_duration
        )

        twist = Twist()
        twist.linear.x = self.push_speed
        twist.angular.z = 0.0

        rate = rospy.Rate(20)
        start_t = rospy.Time.now().to_sec()

        while not rospy.is_shutdown():
            now = rospy.Time.now().to_sec()

            if now - start_t >= self.push_duration:
                break

            self.cmd_pub.publish(twist)
            rate.sleep()

        self.stop_robot()
        rospy.loginfo("Push finished.")

        self.clear_costmaps()

    def run(self):
        if self.step == "pre_push":
            self.send_move_base_goal(
                self.pre_push_xy[0],
                self.pre_push_xy[1],
                self.push_yaw,
                "pre_push"
            )
            return

        if self.step == "push":
            self.push_forward()
            return

        if self.step == "goal":
            self.send_move_base_goal(
                self.goal_xy[0],
                self.goal_xy[1],
                self.goal_yaw,
                "goal"
            )
            return

        if self.step == "full":
            ok = self.send_move_base_goal(
                self.pre_push_xy[0],
                self.pre_push_xy[1],
                self.push_yaw,
                "pre_push"
            )

            if not ok:
                rospy.logwarn("Failed to reach pre_push. Stop full execution.")
                return

            self.push_forward()

            self.send_move_base_goal(
                self.goal_xy[0],
                self.goal_xy[1],
                self.goal_yaw,
                "goal"
            )
            return

        rospy.logerr("Unknown step: %s", self.step)


def main():
    rospy.init_node("fetch_soccer_safe010_step_executor")
    node = StepExecutor()
    node.run()


if __name__ == "__main__":
    main()
