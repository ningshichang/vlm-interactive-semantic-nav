#!/usr/bin/env python3
import rospy
import tf
import tf2_ros

from gazebo_msgs.msg import LinkStates
from geometry_msgs.msg import TransformStamped

from tf.transformations import (
    translation_matrix,
    quaternion_matrix,
    inverse_matrix,
    translation_from_matrix,
    quaternion_from_matrix
)


class GazeboGTMapOdomTF:
    def __init__(self):
        self.link_states_topic = rospy.get_param("~link_states_topic", "/gazebo/link_states")
        self.gazebo_link_name = rospy.get_param("~gazebo_link_name", "fetch::base_link")

        self.map_frame = rospy.get_param("~map_frame", "map")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_link")

        self.link_index = None
        self.T_map_base_gt = None

        self.tf_listener = tf.TransformListener()
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.sub = rospy.Subscriber(
            self.link_states_topic,
            LinkStates,
            self.link_states_callback,
            queue_size=1
        )

        self.timer = rospy.Timer(rospy.Duration(0.05), self.publish_tf)

        rospy.loginfo("gazebo_gt_map_odom_tf started")
        rospy.loginfo("link_states_topic: %s", self.link_states_topic)
        rospy.loginfo("gazebo_link_name: %s", self.gazebo_link_name)
        rospy.loginfo("publishing TF: %s -> %s", self.map_frame, self.odom_frame)

    def pose_to_matrix(self, pose):
        """
        Gazebo link pose 转 4x4 矩阵。

        /gazebo/link_states 里的 fetch::base_link 是 Gazebo world 坐标下的真值位姿。
        因为我们的 RGB-D 地图也是用 Gazebo world 坐标生成的，
        所以这里可以近似看作 T_map_base_gt。
        """
        t = [
            pose.position.x,
            pose.position.y,
            pose.position.z
        ]

        q = [
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w
        ]

        return translation_matrix(t) @ quaternion_matrix(q)

    def transform_to_matrix(self, trans, quat):
        """
        ROS TF 的平移和四元数转 4x4 矩阵。
        """
        return translation_matrix(trans) @ quaternion_matrix(quat)

    def link_states_callback(self, msg):
        """
        从 /gazebo/link_states 中找到 fetch::base_link 的真值位姿。
        """
        if self.link_index is None:
            if self.gazebo_link_name not in msg.name:
                rospy.logwarn_throttle(
                    2.0,
                    "Cannot find %s in /gazebo/link_states",
                    self.gazebo_link_name
                )
                return

            self.link_index = msg.name.index(self.gazebo_link_name)
            rospy.loginfo(
                "Found gazebo link %s at index %d",
                self.gazebo_link_name,
                self.link_index
            )

        self.T_map_base_gt = self.pose_to_matrix(msg.pose[self.link_index])

    def publish_tf(self, event):
        """
        发布 map -> odom。

        已知：
          T_map_base_gt：Gazebo 真值 base_link 位姿
          T_odom_base：ROS 里程计 TF

        需要：
          T_map_odom

        因为：
          T_map_base = T_map_odom * T_odom_base

        所以：
          T_map_odom = T_map_base * inverse(T_odom_base)
        """
        if self.T_map_base_gt is None:
            return

        try:
            trans, quat = self.tf_listener.lookupTransform(
                self.odom_frame,
                self.base_frame,
                rospy.Time(0)
            )
        except Exception as e:
            rospy.logwarn_throttle(
                2.0,
                "Waiting for TF %s -> %s: %s",
                self.odom_frame,
                self.base_frame,
                str(e)
            )
            return

        T_odom_base = self.transform_to_matrix(trans, quat)

        T_map_odom = self.T_map_base_gt @ inverse_matrix(T_odom_base)

        out_trans = translation_from_matrix(T_map_odom)
        out_quat = quaternion_from_matrix(T_map_odom)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = rospy.Time.now()
        tf_msg.header.frame_id = self.map_frame
        tf_msg.child_frame_id = self.odom_frame

        tf_msg.transform.translation.x = out_trans[0]
        tf_msg.transform.translation.y = out_trans[1]
        tf_msg.transform.translation.z = out_trans[2]

        tf_msg.transform.rotation.x = out_quat[0]
        tf_msg.transform.rotation.y = out_quat[1]
        tf_msg.transform.rotation.z = out_quat[2]
        tf_msg.transform.rotation.w = out_quat[3]

        self.tf_broadcaster.sendTransform(tf_msg)


def main():
    rospy.init_node("gazebo_gt_map_odom_tf")
    GazeboGTMapOdomTF()
    rospy.spin()


if __name__ == "__main__":
    main()
