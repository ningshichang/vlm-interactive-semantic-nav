#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import message_filters


class FetchRGBDListener:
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

        rospy.loginfo("FetchRGBDListener started.")
        rospy.loginfo("RGB topic: %s", self.rgb_topic)
        rospy.loginfo("Depth topic: %s", self.depth_topic)
        rospy.loginfo("CameraInfo topic: %s", self.info_topic)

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
        """
        Gazebo/RealSense 常见两种深度格式：
        float32: 单位通常是 meter
        uint16: 单位通常是 millimeter，需要除以 1000
        """
        if depth.dtype == np.uint16:
            return depth.astype(np.float32) / 1000.0

        return depth.astype(np.float32)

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

        valid = np.isfinite(depth)
        valid = valid & (depth > 0.05)
        valid = valid & (depth < 10.0)

        if np.count_nonzero(valid) == 0:
            rospy.logwarn_throttle(1.0, "No valid depth pixels.")
            return

        depth_min = float(np.min(depth[valid]))
        depth_max = float(np.max(depth[valid]))
        depth_mean = float(np.mean(depth[valid]))

        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        msg = (
            "\nFetch RGB-D frame received:"
            "\n  rgb frame_id: {}"
            "\n  depth frame_id: {}"
            "\n  RGB shape: {}"
            "\n  Depth shape: {}"
            "\n  Depth dtype: {}"
            "\n  Depth min/max/mean: {:.3f} / {:.3f} / {:.3f} m"
            "\n  fx, fy, cx, cy: {:.2f}, {:.2f}, {:.2f}, {:.2f}"
        ).format(
            rgb_msg.header.frame_id,
            depth_msg.header.frame_id,
            rgb.shape,
            depth.shape,
            depth_raw.dtype,
            depth_min,
            depth_max,
            depth_mean,
            fx,
            fy,
            cx,
            cy
        )

        rospy.loginfo_throttle(1.0, msg)


if __name__ == "__main__":
    rospy.init_node("fetch_rgbd_listener")
    node = FetchRGBDListener()
    rospy.spin()
