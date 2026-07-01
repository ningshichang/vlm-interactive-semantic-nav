#!/usr/bin/env python3
import math
import yaml
import rospy
import actionlib

from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_srvs.srv import Empty


def yaw_to_quat(yaw):
    qz = math.sin(yaw * 0.5)
    qw = math.cos(yaw * 0.5)
    return qz, qw


def make_move_base_goal(x, y, yaw, frame_id="map"):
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


def clear_costmaps():
    try:
        rospy.wait_for_service("/move_base/clear_costmaps", timeout=5.0)
        clear_srv = rospy.ServiceProxy("/move_base/clear_costmaps", Empty)
        clear_srv()
        rospy.loginfo("Called /move_base/clear_costmaps")
    except Exception as e:
        rospy.logwarn("Failed to clear costmaps: %s", str(e))


def main():
    rospy.init_node("send_vlmap_goal_to_move_base")

    goal_yaml = rospy.get_param(
        "~goal_yaml",
        "/home/nsc/concept-graphs/semantic_nav_sim/outputs/exp1_vlmap_lite_query_doorway/selected_goal_doorway.yaml"
    )

    timeout = float(rospy.get_param("~timeout", 180.0))
    clear_before_send = bool(rospy.get_param("~clear_costmaps", True))

    rospy.loginfo("Loading semantic goal yaml: %s", goal_yaml)

    with open(goal_yaml, "r") as f:
        data = yaml.safe_load(f)

    g = data["goal"]

    frame_id = g.get("frame_id", "map")
    query = g.get("query", "unknown")
    x = float(g["x"])
    y = float(g["y"])
    yaw = float(g["yaw"])

    rospy.loginfo("Semantic query: %s", query)
    rospy.loginfo("Selected goal: x=%.3f, y=%.3f, yaw=%.3f", x, y, yaw)

    if clear_before_send:
        clear_costmaps()

    client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)

    rospy.loginfo("Waiting for /move_base action server...")
    client.wait_for_server()

    goal = make_move_base_goal(x, y, yaw, frame_id)

    rospy.loginfo("Sending semantic navigation goal to move_base...")
    client.send_goal(goal)

    finished = client.wait_for_result(rospy.Duration(timeout))

    if not finished:
        rospy.logwarn("Navigation timeout. Cancelling goal.")
        client.cancel_goal()
        return

    state = client.get_state()
    rospy.loginfo("move_base state: %s", state)

    if state == 3:
        rospy.loginfo("Semantic navigation succeeded.")
    else:
        rospy.logwarn("Semantic navigation failed or was interrupted. state=%s", state)


if __name__ == "__main__":
    main()
