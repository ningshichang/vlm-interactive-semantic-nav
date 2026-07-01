#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import rospy

from geometry_msgs.msg import PoseStamped
import tf2_ros
import tf.transformations as tft


class FetchAffordanceSemanticGoal:
    def __init__(self):
        # 读取 affordance object map
        self.map_json = os.path.expanduser(
            rospy.get_param(
                "~map_json",
                "~/fetch_ws/src/fetch_semantic_nav/output/fetch_affordance_object_map.json"
            )
        )

        # 可以用 label 选择目标
        self.target_label = rospy.get_param(
            "~target_label",
            "center_region"
        )

        # 也可以用 object_id 选择目标。
        # 默认 -1 表示不用 id，用 target_label。
        self.target_id = int(
            rospy.get_param(
                "~target_id",
                -1
            )
        )

        # 停在物体前方多远的位置
        self.approach_distance = float(
            rospy.get_param(
                "~approach_distance",
                0.8
            )
        )

        self.map_frame = rospy.get_param(
            "~map_frame",
            "map"
        )

        self.base_frame = rospy.get_param(
            "~base_frame",
            "base_link"
        )

        self.goal_topic = rospy.get_param(
            "~goal_topic",
            "/move_base_simple/goal"
        )

        self.interaction_plan_json = os.path.expanduser(
            rospy.get_param(
                "~interaction_plan_json",
                "~/fetch_ws/src/fetch_semantic_nav/output/fetch_interaction_plan.json"
            )
        )

        os.makedirs(
            os.path.dirname(self.interaction_plan_json),
            exist_ok=True
        )

        self.goal_pub = rospy.Publisher(
            self.goal_topic,
            PoseStamped,
            queue_size=1
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        rospy.loginfo("FetchAffordanceSemanticGoal started.")
        rospy.loginfo("Map json: %s", self.map_json)
        rospy.loginfo("Target label: %s", self.target_label)
        rospy.loginfo("Target id: %d", self.target_id)
        rospy.loginfo("Approach distance: %.3f", self.approach_distance)
        rospy.loginfo("Goal topic: %s", self.goal_topic)

    def load_map(self):
        if not os.path.exists(self.map_json):
            raise RuntimeError(
                "Map json not found: {}".format(self.map_json)
            )

        with open(self.map_json, "r", encoding="utf-8") as f:
            return json.load(f)

    def find_target_object(self, data):
        objects = data.get("objects", [])

        if self.target_id >= 0:
            for obj in objects:
                if int(obj.get("object_id", -999)) == self.target_id:
                    return obj

            raise RuntimeError(
                "Target id {} not found in object map.".format(self.target_id)
            )

        for obj in objects:
            if str(obj.get("label", "")) == self.target_label:
                return obj

        raise RuntimeError(
            "Target label '{}' not found in object map.".format(self.target_label)
        )

    def get_robot_pose_xy_yaw(self):
        trans = self.tf_buffer.lookup_transform(
            self.map_frame,
            self.base_frame,
            rospy.Time(0),
            rospy.Duration(1.0)
        )

        x = trans.transform.translation.x
        y = trans.transform.translation.y

        q = trans.transform.rotation
        quat = [q.x, q.y, q.z, q.w]

        roll, pitch, yaw = tft.euler_from_quaternion(quat)

        return x, y, yaw

    def compute_approach_goal(self, obj, robot_x, robot_y):
        center = obj["center_3d"]

        obj_x = float(center[0])
        obj_y = float(center[1])

        # 从物体指向机器人方向
        dx = robot_x - obj_x
        dy = robot_y - obj_y

        dist = math.sqrt(dx * dx + dy * dy)

        if dist < 1e-4:
            # 如果机器人和物体位置几乎重合，就默认从 x 负方向靠近
            ux = -1.0
            uy = 0.0
        else:
            ux = dx / dist
            uy = dy / dist

        goal_x = obj_x + ux * self.approach_distance
        goal_y = obj_y + uy * self.approach_distance

        # 机器人到达 goal 后，朝向物体
        yaw = math.atan2(
            obj_y - goal_y,
            obj_x - goal_x
        )

        return goal_x, goal_y, yaw

    def make_goal_msg(self, x, y, yaw):
        goal = PoseStamped()

        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = self.map_frame

        goal.pose.position.x = float(x)
        goal.pose.position.y = float(y)
        goal.pose.position.z = 0.0

        quat = tft.quaternion_from_euler(
            0.0,
            0.0,
            yaw
        )

        goal.pose.orientation.x = quat[0]
        goal.pose.orientation.y = quat[1]
        goal.pose.orientation.z = quat[2]
        goal.pose.orientation.w = quat[3]

        return goal

    def save_interaction_plan(self, obj, goal_x, goal_y, goal_yaw):
        plan = {
            "scene_id": "fetch_small_house_3dgems",
            "frame_id": self.map_frame,
            "target_object": {
                "object_id": obj.get("object_id"),
                "label": obj.get("label"),
                "affordance": obj.get("affordance"),
                "traversability": obj.get("traversability"),
                "interaction": obj.get("interaction"),
                "nav_policy": obj.get("nav_policy"),
                "center_3d": obj.get("center_3d")
            },
            "navigation_goal": {
                "x": float(goal_x),
                "y": float(goal_y),
                "yaw": float(goal_yaw),
                "approach_distance": float(self.approach_distance)
            },
            "planned_action": None
        }

        affordance = str(obj.get("affordance", "unknown"))
        policy = str(obj.get("nav_policy", "unknown"))

        if policy == "navigate_near_or_interact" or affordance == "movable":
            plan["planned_action"] = {
                "type": "mobile_manipulation_prepare",
                "description": "Navigate near the movable object and prepare to interact or move it if needed."
            }
        elif policy == "navigate_near":
            plan["planned_action"] = {
                "type": "navigation_only",
                "description": "Navigate near the target object."
            }
        elif policy == "do_not_goal_inside":
            plan["planned_action"] = {
                "type": "reject_navigation",
                "description": "Do not send a goal inside or too close to a non-traversable obstacle."
            }
        else:
            plan["planned_action"] = {
                "type": "manual_check",
                "description": "Unknown navigation policy. Manual check required."
            }

        with open(self.interaction_plan_json, "w", encoding="utf-8") as f:
            json.dump(
                plan,
                f,
                indent=2,
                ensure_ascii=False
            )

        rospy.loginfo(
            "Saved interaction plan: %s",
            self.interaction_plan_json
        )

    def run_once(self):
        data = self.load_map()
        obj = self.find_target_object(data)

        label = obj.get("label", "unknown")
        affordance = obj.get("affordance", "unknown")
        traversability = obj.get("traversability", "unknown")
        nav_policy = obj.get("nav_policy", "unknown")

        rospy.loginfo(
            "Selected object: id=%s, label=%s, affordance=%s, traversability=%s, nav_policy=%s",
            str(obj.get("object_id")),
            label,
            affordance,
            traversability,
            nav_policy
        )

        # obstacle 不发布导航目标
        if nav_policy == "do_not_goal_inside":
            rospy.logwarn(
                "Reject navigation: object '%s' is marked as obstacle / non_traversable / do_not_goal_inside.",
                label
            )

            self.save_interaction_plan(
                obj,
                0.0,
                0.0,
                0.0
            )

            return

        robot_x, robot_y, robot_yaw = self.get_robot_pose_xy_yaw()

        rospy.loginfo(
            "Current robot pose in %s: x=%.3f, y=%.3f, yaw=%.3f",
            self.map_frame,
            robot_x,
            robot_y,
            robot_yaw
        )

        goal_x, goal_y, goal_yaw = self.compute_approach_goal(
            obj,
            robot_x,
            robot_y
        )

        goal = self.make_goal_msg(
            goal_x,
            goal_y,
            goal_yaw
        )

        self.save_interaction_plan(
            obj,
            goal_x,
            goal_y,
            goal_yaw
        )

        rospy.sleep(0.5)

        # 连续发布几次，避免刚启动时订阅者还没连接
        for i in range(3):
            self.goal_pub.publish(goal)
            rospy.sleep(0.2)

        rospy.loginfo(
            "Published semantic navigation goal for '%s': x=%.3f, y=%.3f, yaw=%.3f",
            label,
            goal_x,
            goal_y,
            goal_yaw
        )

        if nav_policy == "navigate_near_or_interact":
            rospy.logwarn(
                "This is a movable object. Navigation goal was published near it, and an interaction plan was generated."
            )


if __name__ == "__main__":
    rospy.init_node("fetch_affordance_semantic_goal")

    node = FetchAffordanceSemanticGoal()

    try:
        node.run_once()
    except Exception as e:
        rospy.logerr("Failed: %s", str(e))

    rospy.sleep(1.0)
