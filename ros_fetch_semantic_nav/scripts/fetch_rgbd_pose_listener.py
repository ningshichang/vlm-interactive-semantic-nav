#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import message_filters

import tf2_ros
import tf.transformations as tft


class FetchRGBDPoseListener:
    def __init__(self):
        self.bridge = CvBridge()

        self.rgb_topic = rospy.get_param(
            "~rgb_topic",
            "/head_camera/rgb/image_raw"
        )

        self.depth_topic = rospy.get_param(
            "~depth_topic",
            "/head_camera/depth_registered/image_raw"
        )

        self.info_topic = rospy.get_param(
            "~info_topic",
            "/head_camera/rgb/camera_info"
        )

        self.fixed_frame = rospy.get_param(
            "~fixed_frame",
            "map"
        )

        self.camera_frame = rospy.get_param(
            "~camera_frame",
            "head_camera_rgb_optical_frame"
        )

        self.max_depth = float(
            rospy.get_param(
                "~max_depth",
                8.0
            )
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        rospy.loginfo("FetchRGBDPoseListener started.")
        rospy.loginfo("RGB topic: %s", self.rgb_topic)
        rospy.loginfo("Depth topic: %s", self.depth_topic)
        rospy.loginfo("CameraInfo topic: %s", self.info_topic)
        rospy.loginfo("Fixed frame: %s", self.fixed_frame)
        rospy.loginfo("Camera frame: %s", self.camera_frame)

        rgb_sub = message_filters.Subscriber(self.rgb_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        info_sub = message_filters.Subscriber(self.info_topic, CameraInfo)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, info_sub],
            queue_size=10,
            slop=0.1
        )

        self.sync.registerCallback(self.callback)

    def convert_depth_to_meters(self, depth):
        if depth.dtype == np.uint16:
            return depth.astype(np.float32) / 1000.0

        return depth.astype(np.float32)

    def transform_to_matrix(self, trans):
        translation = trans.transform.translation
        rotation = trans.transform.rotation

        q = [
            rotation.x,
            rotation.y,
            rotation.z,
            rotation.w
        ]

        T = tft.quaternion_matrix(q)

        T[0, 3] = translation.x
        T[1, 3] = translation.y
        T[2, 3] = translation.z

        return T

    def get_camera_pose(self):
        trans = self.tf_buffer.lookup_transform(
            self.fixed_frame,
            self.camera_frame,
            rospy.Time(0),
            rospy.Duration(1.0)
        )

        T = self.transform_to_matrix(trans)

        return trans, T

    def callback(self, rgb_msg, depth_msg, info_msg):
        try:
            rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg,
                desired_encoding="rgb8"
            )

            depth_raw = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding="passthrough"
            )

        except Exception as e:
            rospy.logerr("cv_bridge failed: %s", str(e))
            return

        rgb = np.asarray(rgb)
        depth = self.convert_depth_to_meters(np.asarray(depth_raw))

        K = np.array(info_msg.K, dtype=np.float32).reshape(3, 3)

        finite = np.isfinite(depth)
        valid = np.zeros_like(finite, dtype=bool)
        valid[finite] = (
            (depth[finite] > 0.05) &
            (depth[finite] < self.max_depth)
        )

        if np.count_nonzero(valid) == 0:
            rospy.logwarn_throttle(1.0, "No valid depth pixels.")
            return

        try:
            trans, T = self.get_camera_pose()

        except Exception as e:
            rospy.logwarn_throttle(
                1.0,
                "TF lookup failed: %s -> %s, error: %s",
                self.fixed_frame,
                self.camera_frame,
                str(e)
            )
            return

        depth_min = float(np.min(depth[valid]))
        depth_max = float(np.max(depth[valid]))
        depth_mean = float(np.mean(depth[valid]))

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])

        x = float(trans.transform.translation.x)
        y = float(trans.transform.translation.y)
        z = float(trans.transform.translation.z)

        msg = (
            "\nFetch RGB-D + Pose received:"
            "\n  rgb frame_id: {}"
            "\n  depth frame_id: {}"
            "\n  fixed frame: {}"
            "\n  camera frame: {}"
            "\n  RGB shape: {}"
            "\n  Depth shape: {}"
            "\n  Depth dtype: {}"
            "\n  Depth min/max/mean: {:.3f} / {:.3f} / {:.3f} m"
            "\n  fx, fy, cx, cy: {:.2f}, {:.2f}, {:.2f}, {:.2f}"
            "\n  Camera position in {}: x={:.3f}, y={:.3f}, z={:.3f}"
            "\n  Camera pose matrix:\n{}"
        ).format(
            rgb_msg.header.frame_id,
            depth_msg.header.frame_id,
            self.fixed_frame,
            self.camera_frame,
            rgb.shape,
            depth.shape,
            depth_raw.dtype,
            depth_min,
            depth_max,
            depth_mean,
            fx,
            fy,
            cx,
            cy,
            self.fixed_frame,
            x,
            y,
            z,
            np.array2string(T, precision=3, suppress_small=True)
        )

        rospy.loginfo_throttle(1.0, msg)


if __name__ == "__main__":
    rospy.init_node("fetch_rgbd_pose_listener")
    node = FetchRGBDPoseListener()
    rospy.spin()
