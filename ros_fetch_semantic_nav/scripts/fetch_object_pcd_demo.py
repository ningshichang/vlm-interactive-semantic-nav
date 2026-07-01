#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import struct
import rospy
import numpy as np

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header
from cv_bridge import CvBridge
import message_filters
import sensor_msgs.point_cloud2 as pc2

import tf2_ros
import tf.transformations as tft


class FetchObjectPCDDemo:
    def __init__(self):
        self.bridge = CvBridge()

        self.rgb_topic = rospy.get_param("~rgb_topic", "/head_camera/rgb/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/head_camera/depth_registered/image_raw")
        self.info_topic = rospy.get_param("~info_topic", "/head_camera/rgb/camera_info")

        self.fixed_frame = rospy.get_param("~fixed_frame", "map")
        self.max_depth = float(rospy.get_param("~max_depth", 8.0))
        self.stride = int(rospy.get_param("~stride", 3))

        self.cx_ratio = float(rospy.get_param("~cx_ratio", 0.50))
        self.cy_ratio = float(rospy.get_param("~cy_ratio", 0.50))
        self.w_ratio = float(rospy.get_param("~w_ratio", 0.30))
        self.h_ratio = float(rospy.get_param("~h_ratio", 0.30))

        self.auto_find_valid_bbox = bool(rospy.get_param("~auto_find_valid_bbox", True))

        self.output_json = os.path.expanduser(
            rospy.get_param(
                "~output_json",
                "~/fetch_ws/src/fetch_semantic_nav/output/fetch_object_map_demo.json"
            )
        )

        os.makedirs(os.path.dirname(self.output_json), exist_ok=True)

        self.cloud_pub = rospy.Publisher(
            "/fetch_semantic_nav/object_cloud",
            PointCloud2,
            queue_size=1
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        rgb_sub = message_filters.Subscriber(self.rgb_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        info_sub = message_filters.Subscriber(self.info_topic, CameraInfo)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, info_sub],
            queue_size=10,
            slop=0.1
        )

        self.sync.registerCallback(self.callback)

        rospy.loginfo("FetchObjectPCDDemo started.")
        rospy.loginfo("RGB topic: %s", self.rgb_topic)
        rospy.loginfo("Depth topic: %s", self.depth_topic)
        rospy.loginfo("CameraInfo topic: %s", self.info_topic)
        rospy.loginfo("Fixed frame: %s", self.fixed_frame)
        rospy.loginfo("Auto find valid bbox: %s", str(self.auto_find_valid_bbox))
        rospy.loginfo("Output json: %s", self.output_json)

    def convert_depth_to_meters(self, depth):
        if depth.dtype == np.uint16:
            return depth.astype(np.float32) / 1000.0
        return depth.astype(np.float32)

    def transform_to_matrix(self, trans):
        translation = trans.transform.translation
        rotation = trans.transform.rotation

        q = [rotation.x, rotation.y, rotation.z, rotation.w]
        T = tft.quaternion_matrix(q)

        T[0, 3] = translation.x
        T[1, 3] = translation.y
        T[2, 3] = translation.z

        return T

    def rgb_to_float(self, r, g, b):
        rgb_uint32 = (int(r) << 16) | (int(g) << 8) | int(b)
        return struct.unpack("f", struct.pack("I", rgb_uint32))[0]

    def make_cloud_msg(self, cloud_points, frame_id):
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = frame_id

        fields = [
            PointField("x", 0, PointField.FLOAT32, 1),
            PointField("y", 4, PointField.FLOAT32, 1),
            PointField("z", 8, PointField.FLOAT32, 1),
            PointField("rgb", 12, PointField.FLOAT32, 1),
        ]

        return pc2.create_cloud(header, fields, cloud_points)

    def bbox_from_ratios(self, image_width, image_height, cx_ratio, cy_ratio, w_ratio, h_ratio):
        cx = int(image_width * cx_ratio)
        cy = int(image_height * cy_ratio)

        bw = int(image_width * w_ratio)
        bh = int(image_height * h_ratio)

        u_min = max(0, int(cx - bw / 2))
        u_max = min(image_width - 1, int(cx + bw / 2))
        v_min = max(0, int(cy - bh / 2))
        v_max = min(image_height - 1, int(cy + bh / 2))

        return u_min, v_min, u_max, v_max

    def count_valid_depth_in_bbox(self, depth, bbox):
        u_min, v_min, u_max, v_max = bbox
        crop = depth[v_min:v_max, u_min:u_max]

        finite = np.isfinite(crop)
        valid = np.zeros_like(finite, dtype=bool)
        valid[finite] = (crop[finite] > 0.05) & (crop[finite] < self.max_depth)

        return int(np.count_nonzero(valid)), int(crop.size)

    def find_best_valid_bbox(self, depth):
        h, w = depth.shape

        candidates = []

        cx_list = [0.25, 0.35, 0.50, 0.65, 0.75]
        cy_list = [0.25, 0.35, 0.50, 0.65, 0.75]

        for cx_ratio in cx_list:
            for cy_ratio in cy_list:
                bbox = self.bbox_from_ratios(
                    w,
                    h,
                    cx_ratio,
                    cy_ratio,
                    self.w_ratio,
                    self.h_ratio
                )

                valid_count, total_count = self.count_valid_depth_in_bbox(depth, bbox)

                candidates.append(
                    {
                        "bbox": bbox,
                        "cx_ratio": cx_ratio,
                        "cy_ratio": cy_ratio,
                        "valid_count": valid_count,
                        "total_count": total_count,
                        "valid_ratio": float(valid_count) / max(1, total_count)
                    }
                )

        candidates.sort(key=lambda x: x["valid_count"], reverse=True)
        return candidates[0], candidates

    def callback(self, rgb_msg, depth_msg, info_msg):
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
            depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        except Exception as e:
            rospy.logerr("cv_bridge failed: %s", str(e))
            return

        rgb = np.asarray(rgb)
        depth = self.convert_depth_to_meters(np.asarray(depth_raw))
        K = np.array(info_msg.K, dtype=np.float32).reshape(3, 3)

        camera_frame = rgb_msg.header.frame_id.lstrip("/")

        try:
            trans = self.tf_buffer.lookup_transform(
                self.fixed_frame,
                camera_frame,
                rospy.Time(0),
                rospy.Duration(0.5)
            )
            T = self.transform_to_matrix(trans)

        except Exception as e:
            rospy.logwarn_throttle(
                1.0,
                "TF lookup failed: %s -> %s, error: %s",
                self.fixed_frame,
                camera_frame,
                str(e)
            )
            return

        h, w = depth.shape

        center_bbox = self.bbox_from_ratios(
            w,
            h,
            self.cx_ratio,
            self.cy_ratio,
            self.w_ratio,
            self.h_ratio
        )

        center_valid, center_total = self.count_valid_depth_in_bbox(depth, center_bbox)

        selected_bbox = center_bbox
        selected_source = "center_bbox"

        if center_valid == 0 and self.auto_find_valid_bbox:
            best, candidates = self.find_best_valid_bbox(depth)
            selected_bbox = best["bbox"]
            selected_source = "auto_valid_bbox"

            rospy.logwarn_throttle(
                1.0,
                "Center bbox has no valid depth. Auto selected bbox u[%d:%d], v[%d:%d], valid=%d/%d, center_ratio=(%.2f, %.2f)",
                selected_bbox[0],
                selected_bbox[2],
                selected_bbox[1],
                selected_bbox[3],
                best["valid_count"],
                best["total_count"],
                best["cx_ratio"],
                best["cy_ratio"]
            )

        u_min, v_min, u_max, v_max = selected_bbox

        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        us = np.arange(u_min, u_max, self.stride)
        vs = np.arange(v_min, v_max, self.stride)
        uu, vv = np.meshgrid(us, vs)

        z = depth[vv, uu].astype(np.float32)

        finite = np.isfinite(z)
        valid = np.zeros_like(finite, dtype=bool)
        valid[finite] = (z[finite] > 0.05) & (z[finite] < self.max_depth)

        if np.count_nonzero(valid) == 0:
            rospy.logwarn_throttle(
                1.0,
                "No valid depth in selected bbox u[%d:%d], v[%d:%d].",
                u_min,
                u_max,
                v_min,
                v_max
            )
            return

        uu_valid = uu[valid].astype(np.float32)
        vv_valid = vv[valid].astype(np.float32)
        z_valid = z[valid]

        x = (uu_valid - cx) * z_valid / fx
        y = (vv_valid - cy) * z_valid / fy
        zc = z_valid

        pts_cam = np.stack([x, y, zc, np.ones_like(zc)], axis=1)
        pts_world = (T @ pts_cam.T).T[:, :3]

        colors = rgb[vv[valid], uu[valid], :]

        cloud_points = []
        for p, c in zip(pts_world, colors):
            r, g, b = c[0], c[1], c[2]
            rgb_float = self.rgb_to_float(r, g, b)
            cloud_points.append([p[0], p[1], p[2], rgb_float])

        center = np.mean(pts_world, axis=0)
        min_xyz = np.min(pts_world, axis=0)
        max_xyz = np.max(pts_world, axis=0)
        extent = max_xyz - min_xyz

        cloud_msg = self.make_cloud_msg(cloud_points, self.fixed_frame)
        self.cloud_pub.publish(cloud_msg)

        object_map = {
            "scene_id": "fetch_small_house_3dgems",
            "frame_id": self.fixed_frame,
            "camera_frame": camera_frame,
            "map_type": "fetch_minimal_object_map",
            "objects": [
                {
                    "object_id": 0,
                    "label": "demo_object",
                    "source": selected_source,
                    "bbox_2d": [int(u_min), int(v_min), int(u_max), int(v_max)],
                    "center_3d": [float(center[0]), float(center[1]), float(center[2])],
                    "min_xyz": [float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])],
                    "max_xyz": [float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])],
                    "extent_3d": [float(extent[0]), float(extent[1]), float(extent[2])],
                    "num_points": int(len(cloud_points)),
                    "depth_min": float(np.min(z_valid)),
                    "depth_max": float(np.max(z_valid))
                }
            ]
        }

        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(object_map, f, indent=2, ensure_ascii=False)

        rospy.loginfo_throttle(
            1.0,
            "\nFetch object cloud generated:"
            "\n  source: %s"
            "\n  bbox: u[%d:%d], v[%d:%d]"
            "\n  center bbox valid depth: %d/%d"
            "\n  selected points: %d"
            "\n  center in %s: x=%.3f, y=%.3f, z=%.3f"
            "\n  extent: dx=%.3f, dy=%.3f, dz=%.3f"
            "\n  depth min/max: %.3f / %.3f"
            "\n  saved json: %s",
            selected_source,
            u_min,
            u_max,
            v_min,
            v_max,
            center_valid,
            center_total,
            len(cloud_points),
            self.fixed_frame,
            center[0],
            center[1],
            center[2],
            extent[0],
            extent[1],
            extent[2],
            float(np.min(z_valid)),
            float(np.max(z_valid)),
            self.output_json
        )


if __name__ == "__main__":
    rospy.init_node("fetch_object_pcd_demo")
    node = FetchObjectPCDDemo()
    rospy.spin()
