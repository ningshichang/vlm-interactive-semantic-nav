#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy
import numpy as np

from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import TransformStamped

import tf2_ros
import tf.transformations as tft


class GazeboGroundTruthLocalization:
    def __init__(self):
        self.model_name = rospy.get_param("~model_name", "fetch")

        self.map_frame = rospy.get_param("~map_frame", "map")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_link")

        self.publish_rate = float(rospy.get_param("~publish_rate", 60.0))

        # TF 时间容忍。
        # move_base / local planner 有时会查询稍微未来一点的 map->odom。
        # 因此像 AMCL 一样，把 map->odom 的时间戳向未来发布一点，避免 Extrapolation Error。
        self.transform_tolerance = float(rospy.get_param("~transform_tolerance", 0.20))

        # 如果 Gazebo world 和 2D map 原点不完全一致，后面可以调这三个参数
        self.map_x_offset = float(rospy.get_param("~map_x_offset", 0.0))
        self.map_y_offset = float(rospy.get_param("~map_y_offset", 0.0))
        self.map_yaw_offset = float(rospy.get_param("~map_yaw_offset", 0.0))

        self.latest_pose = None
        self.detected_model_name = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.sub = rospy.Subscriber(
            "/gazebo/model_states",
            ModelStates,
            self.model_states_callback,
            queue_size=1
        )

        self.timer = rospy.Timer(
            rospy.Duration(1.0 / self.publish_rate),
            self.publish_tf
        )

        rospy.loginfo("GazeboGroundTruthLocalization started.")
        rospy.loginfo("model_name: %s", self.model_name)
        rospy.loginfo("publishing TF: %s -> %s", self.map_frame, self.odom_frame)
        rospy.loginfo("base_frame: %s", self.base_frame)
        rospy.loginfo("publish_rate: %.1f Hz", self.publish_rate)
        rospy.loginfo("transform_tolerance: %.3f s", self.transform_tolerance)

    def model_states_callback(self, msg):
        index = None

        # 优先精确匹配
        if self.model_name in msg.name:
            index = msg.name.index(self.model_name)
            self.detected_model_name = self.model_name
        else:
            # 如果模型名不是 fetch，自动找包含 fetch 的模型
            for i, name in enumerate(msg.name):
                if "fetch" in name.lower():
                    index = i
                    self.detected_model_name = name
                    rospy.logwarn_once(
                        "Requested model '%s' not found. Auto using Gazebo model '%s'.",
                        self.model_name,
                        name
                    )
                    break

        if index is None:
            rospy.logwarn_throttle(
                2.0,
                "Fetch model not found in /gazebo/model_states. Available models: %s",
                str(msg.name)
            )
            return

        self.latest_pose = msg.pose[index]

    def yaw_from_quaternion(self, q):
        quat = [q.x, q.y, q.z, q.w]
        roll, pitch, yaw = tft.euler_from_quaternion(quat)
        return yaw

    def xy_yaw_to_matrix(self, x, y, yaw):
        T = tft.euler_matrix(0.0, 0.0, yaw)
        T[0, 3] = x
        T[1, 3] = y
        T[2, 3] = 0.0
        return T

    def lookup_odom_to_base(self):
        trans = self.tf_buffer.lookup_transform(
            self.odom_frame,
            self.base_frame,
            rospy.Time(0),
            rospy.Duration(0.05)
        )

        x = trans.transform.translation.x
        y = trans.transform.translation.y

        q = trans.transform.rotation
        yaw = self.yaw_from_quaternion(q)

        return x, y, yaw

    def publish_tf(self, event):
        if self.latest_pose is None:
            return

        try:
            odom_x, odom_y, odom_yaw = self.lookup_odom_to_base()
        except Exception as e:
            rospy.logwarn_throttle(
                1.0,
                "Failed to lookup %s -> %s: %s",
                self.odom_frame,
                self.base_frame,
                str(e)
            )
            return

        p = self.latest_pose.position
        q = self.latest_pose.orientation

        gazebo_x = p.x
        gazebo_y = p.y
        gazebo_yaw = self.yaw_from_quaternion(q)

        # Gazebo world 下的 base_link 位姿，经过可调 offset 后作为 map 下真实位姿
        map_base_x = gazebo_x + self.map_x_offset
        map_base_y = gazebo_y + self.map_y_offset
        map_base_yaw = gazebo_yaw + self.map_yaw_offset

        T_map_base = self.xy_yaw_to_matrix(
            map_base_x,
            map_base_y,
            map_base_yaw
        )

        T_odom_base = self.xy_yaw_to_matrix(
            odom_x,
            odom_y,
            odom_yaw
        )

        # 目标是让：
        # map -> odom -> base_link = Gazebo ground truth map -> base_link
        T_map_odom = np.dot(
            T_map_base,
            np.linalg.inv(T_odom_base)
        )

        x = T_map_odom[0, 3]
        y = T_map_odom[1, 3]

        yaw = math.atan2(
            T_map_odom[1, 0],
            T_map_odom[0, 0]
        )

        quat = tft.quaternion_from_euler(0.0, 0.0, yaw)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = rospy.Time.now() + rospy.Duration(self.transform_tolerance)
        tf_msg.header.frame_id = self.map_frame
        tf_msg.child_frame_id = self.odom_frame

        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = 0.0

        tf_msg.transform.rotation.x = quat[0]
        tf_msg.transform.rotation.y = quat[1]
        tf_msg.transform.rotation.z = quat[2]
        tf_msg.transform.rotation.w = quat[3]

        self.tf_broadcaster.sendTransform(tf_msg)

        rospy.loginfo_throttle(
            2.0,
            "GT localization: model=%s, map_base=(%.3f, %.3f, %.3f), map_odom=(%.3f, %.3f, %.3f)",
            str(self.detected_model_name),
            map_base_x,
            map_base_y,
            map_base_yaw,
            x,
            y,
            yaw
        )


if __name__ == "__main__":
    rospy.init_node("gazebo_ground_truth_localization")
    node = GazeboGroundTruthLocalization()
    rospy.spin()
