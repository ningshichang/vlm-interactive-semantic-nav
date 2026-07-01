#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import yaml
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


class FetchAffordanceObjectMapBuilder:
    def __init__(self):
        self.bridge = CvBridge()

        self.rgb_topic = rospy.get_param("~rgb_topic", "/head_camera/rgb/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/head_camera/depth_registered/image_raw")
        self.info_topic = rospy.get_param("~info_topic", "/head_camera/rgb/camera_info")

        self.fixed_frame = rospy.get_param("~fixed_frame", "map")

        self.max_depth = float(rospy.get_param("~max_depth", 8.0))
        self.stride = int(rospy.get_param("~stride", 3))

        # 如果 YAML 里的 bbox 没有有效深度，就自动在附近找一个有深度的区域
        self.auto_adjust_bbox = bool(rospy.get_param("~auto_adjust_bbox", True))

        # 一个 bbox 至少要有多少个有效深度像素，才认为可用
        self.min_valid_pixels = int(rospy.get_param("~min_valid_pixels", 30))

        # 是否打印 bbox 调试信息
        self.debug_bbox = bool(rospy.get_param("~debug_bbox", True))

        self.config_path = os.path.expanduser(
            rospy.get_param(
                "~config_path",
                "~/fetch_ws/src/fetch_semantic_nav/config/fetch_object_specs.yaml"
            )
        )

        self.output_dir = os.path.expanduser(
            rospy.get_param(
                "~output_dir",
                "~/fetch_ws/src/fetch_semantic_nav/output"
            )
        )

        os.makedirs(self.output_dir, exist_ok=True)

        self.multi_object_json = os.path.join(
            self.output_dir,
            "fetch_multi_object_map.json"
        )

        self.affordance_object_json = os.path.join(
            self.output_dir,
            "fetch_affordance_object_map.json"
        )

        self.object_specs = self.load_object_specs()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.all_cloud_pub = rospy.Publisher(
            "/fetch_semantic_nav/affordance_object_cloud",
            PointCloud2,
            queue_size=1
        )

        self.object_cloud_pubs = {}

        for spec in self.object_specs:
            obj_id = int(spec["object_id"])
            topic = "/fetch_semantic_nav/object_cloud_{}".format(obj_id)

            self.object_cloud_pubs[obj_id] = rospy.Publisher(
                topic,
                PointCloud2,
                queue_size=1
            )

        rgb_sub = message_filters.Subscriber(self.rgb_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        info_sub = message_filters.Subscriber(self.info_topic, CameraInfo)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, info_sub],
            queue_size=10,
            slop=0.1
        )

        self.sync.registerCallback(self.callback)

        rospy.loginfo("FetchAffordanceObjectMapBuilder started.")
        rospy.loginfo("RGB topic: %s", self.rgb_topic)
        rospy.loginfo("Depth topic: %s", self.depth_topic)
        rospy.loginfo("CameraInfo topic: %s", self.info_topic)
        rospy.loginfo("Fixed frame: %s", self.fixed_frame)
        rospy.loginfo("Config path: %s", self.config_path)
        rospy.loginfo("Loaded object specs: %d", len(self.object_specs))
        rospy.loginfo("Auto adjust bbox: %s", str(self.auto_adjust_bbox))
        rospy.loginfo("Min valid pixels: %d", self.min_valid_pixels)
        rospy.loginfo("Output multi object map: %s", self.multi_object_json)
        rospy.loginfo("Output affordance object map: %s", self.affordance_object_json)

    def load_object_specs(self):
        if not os.path.exists(self.config_path):
            raise RuntimeError("Config file not found: {}".format(self.config_path))

        with open(self.config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        objects = data.get("objects", [])

        if len(objects) == 0:
            raise RuntimeError("No objects found in config: {}".format(self.config_path))

        return objects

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
        cx = int(image_width * float(cx_ratio))
        cy = int(image_height * float(cy_ratio))

        bw = int(image_width * float(w_ratio))
        bh = int(image_height * float(h_ratio))

        u_min = max(0, int(cx - bw / 2))
        u_max = min(image_width - 1, int(cx + bw / 2))

        v_min = max(0, int(cy - bh / 2))
        v_max = min(image_height - 1, int(cy + bh / 2))

        return u_min, v_min, u_max, v_max

    def bbox_from_spec(self, spec, image_width, image_height):
        return self.bbox_from_ratios(
            image_width,
            image_height,
            float(spec["cx_ratio"]),
            float(spec["cy_ratio"]),
            float(spec["w_ratio"]),
            float(spec["h_ratio"])
        )

    def count_valid_depth_in_bbox(self, depth, bbox):
        u_min, v_min, u_max, v_max = bbox

        crop = depth[v_min:v_max, u_min:u_max]

        if crop.size == 0:
            return 0, 0, None, None

        finite = np.isfinite(crop)

        valid = np.zeros_like(finite, dtype=bool)

        valid[finite] = (
            (crop[finite] > 0.05) &
            (crop[finite] < self.max_depth)
        )

        valid_count = int(np.count_nonzero(valid))
        total_count = int(crop.size)

        if valid_count > 0:
            valid_depth = crop[valid]
            depth_min = float(np.min(valid_depth))
            depth_max = float(np.max(valid_depth))
        else:
            depth_min = None
            depth_max = None

        return valid_count, total_count, depth_min, depth_max

    def choose_bbox_for_object(self, spec, depth):
        """
        先尝试 YAML 中的原始 bbox。
        如果原始 bbox 没有有效深度，就在附近搜索更合适的 bbox。
        """
        h, w = depth.shape

        base_cx = float(spec["cx_ratio"])
        base_cy = float(spec["cy_ratio"])
        bw = float(spec["w_ratio"])
        bh = float(spec["h_ratio"])

        original_bbox = self.bbox_from_spec(spec, w, h)

        original_valid, original_total, original_dmin, original_dmax = self.count_valid_depth_in_bbox(
            depth,
            original_bbox
        )

        if self.debug_bbox:
            rospy.loginfo_throttle(
                1.0,
                "BBox check %s original u[%d:%d] v[%d:%d], valid=%d/%d, depth=%s/%s",
                str(spec["label"]),
                original_bbox[0],
                original_bbox[2],
                original_bbox[1],
                original_bbox[3],
                original_valid,
                original_total,
                str(original_dmin),
                str(original_dmax)
            )

        if original_valid >= self.min_valid_pixels:
            return original_bbox, "fetch_config_bbox", original_valid, original_total

        if not self.auto_adjust_bbox:
            return original_bbox, "fetch_config_bbox_invalid", original_valid, original_total

        # 在原始 bbox 周围搜索。
        # x 方向以原来的 left/center/right 为中心，不会完全乱跑。
        cx_candidates = [
            base_cx,
            base_cx - 0.10,
            base_cx + 0.10,
            base_cx - 0.20,
            base_cx + 0.20
        ]

        cy_candidates = [
            base_cy,
            base_cy - 0.15,
            base_cy + 0.15,
            0.35,
            0.50,
            0.65,
            0.75
        ]

        candidates = []

        for cx_ratio in cx_candidates:
            for cy_ratio in cy_candidates:
                cx_ratio = min(0.90, max(0.10, cx_ratio))
                cy_ratio = min(0.90, max(0.10, cy_ratio))

                bbox = self.bbox_from_ratios(
                    w,
                    h,
                    cx_ratio,
                    cy_ratio,
                    bw,
                    bh
                )

                valid_count, total_count, dmin, dmax = self.count_valid_depth_in_bbox(
                    depth,
                    bbox
                )

                candidates.append(
                    {
                        "bbox": bbox,
                        "cx_ratio": cx_ratio,
                        "cy_ratio": cy_ratio,
                        "valid_count": valid_count,
                        "total_count": total_count,
                        "depth_min": dmin,
                        "depth_max": dmax
                    }
                )

        candidates.sort(
            key=lambda item: item["valid_count"],
            reverse=True
        )

        best = candidates[0]

        if best["valid_count"] >= self.min_valid_pixels:
            rospy.logwarn_throttle(
                1.0,
                "Auto adjusted bbox for %s: original valid=%d/%d, new u[%d:%d] v[%d:%d], valid=%d/%d, center_ratio=(%.2f, %.2f)",
                str(spec["label"]),
                original_valid,
                original_total,
                best["bbox"][0],
                best["bbox"][2],
                best["bbox"][1],
                best["bbox"][3],
                best["valid_count"],
                best["total_count"],
                best["cx_ratio"],
                best["cy_ratio"]
            )

            return best["bbox"], "fetch_config_bbox_auto_adjusted", best["valid_count"], best["total_count"]

        return original_bbox, "fetch_config_bbox_invalid", original_valid, original_total

    def process_one_object(self, spec, rgb, depth, K, T_map_camera):
        selected_bbox, bbox_source, bbox_valid, bbox_total = self.choose_bbox_for_object(
            spec,
            depth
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

        valid[finite] = (
            (z[finite] > 0.05) &
            (z[finite] < self.max_depth)
        )

        if np.count_nonzero(valid) == 0:
            return None, [], selected_bbox, bbox_valid, bbox_total

        uu_valid = uu[valid].astype(np.float32)
        vv_valid = vv[valid].astype(np.float32)
        z_valid = z[valid]

        x = (uu_valid - cx) * z_valid / fx
        y = (vv_valid - cy) * z_valid / fy
        zc = z_valid

        pts_camera = np.stack(
            [
                x,
                y,
                zc,
                np.ones_like(zc)
            ],
            axis=1
        )

        pts_map = (T_map_camera @ pts_camera.T).T[:, :3]

        colors = rgb[vv[valid], uu[valid], :]

        cloud_points = []

        for p, c in zip(pts_map, colors):
            r, g, b = c[0], c[1], c[2]
            rgb_float = self.rgb_to_float(r, g, b)

            cloud_points.append(
                [
                    float(p[0]),
                    float(p[1]),
                    float(p[2]),
                    rgb_float
                ]
            )

        center = np.mean(pts_map, axis=0)
        min_xyz = np.min(pts_map, axis=0)
        max_xyz = np.max(pts_map, axis=0)
        extent = max_xyz - min_xyz

        obj = {
            "object_id": int(spec["object_id"]),
            "label": str(spec["label"]),
            "source": bbox_source,
            "bbox_2d": [
                int(u_min),
                int(v_min),
                int(u_max),
                int(v_max)
            ],
            "bbox_valid_pixels": int(bbox_valid),
            "bbox_total_pixels": int(bbox_total),
            "center_3d": [
                float(center[0]),
                float(center[1]),
                float(center[2])
            ],
            "min_xyz": [
                float(min_xyz[0]),
                float(min_xyz[1]),
                float(min_xyz[2])
            ],
            "max_xyz": [
                float(max_xyz[0]),
                float(max_xyz[1]),
                float(max_xyz[2])
            ],
            "extent_3d": [
                float(extent[0]),
                float(extent[1]),
                float(extent[2])
            ],
            "num_points": int(len(cloud_points)),
            "depth_min": float(np.min(z_valid)),
            "depth_max": float(np.max(z_valid)),
            "affordance": str(spec.get("affordance", "unknown")),
            "traversability": str(spec.get("traversability", "unknown")),
            "interaction": str(spec.get("interaction", "unknown")),
            "nav_policy": str(spec.get("nav_policy", "manual_check"))
        }

        return obj, cloud_points, selected_bbox, bbox_valid, bbox_total

    def save_json(self, path, data):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False
            )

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

        depth = self.convert_depth_to_meters(
            np.asarray(depth_raw)
        )

        K = np.array(
            info_msg.K,
            dtype=np.float32
        ).reshape(3, 3)

        camera_frame = rgb_msg.header.frame_id.lstrip("/")

        try:
            trans = self.tf_buffer.lookup_transform(
                self.fixed_frame,
                camera_frame,
                rospy.Time(0),
                rospy.Duration(0.5)
            )

            T_map_camera = self.transform_to_matrix(trans)

        except Exception as e:
            rospy.logwarn_throttle(
                1.0,
                "TF lookup failed: %s -> %s, error: %s",
                self.fixed_frame,
                camera_frame,
                str(e)
            )
            return

        objects = []
        all_cloud_points = []

        for spec in self.object_specs:
            obj, cloud_points, bbox, bbox_valid, bbox_total = self.process_one_object(
                spec,
                rgb,
                depth,
                K,
                T_map_camera
            )

            if obj is None:
                rospy.logwarn_throttle(
                    1.0,
                    "Object %s still has no valid depth points. bbox u[%d:%d] v[%d:%d], valid=%d/%d",
                    str(spec.get("label", "unknown")),
                    bbox[0],
                    bbox[2],
                    bbox[1],
                    bbox[3],
                    bbox_valid,
                    bbox_total
                )
                continue

            objects.append(obj)
            all_cloud_points.extend(cloud_points)

            obj_id = int(spec["object_id"])

            self.object_cloud_pubs[obj_id].publish(
                self.make_cloud_msg(
                    cloud_points,
                    self.fixed_frame
                )
            )

        if len(objects) == 0:
            rospy.logwarn_throttle(
                1.0,
                "No valid objects generated."
            )
            return

        self.all_cloud_pub.publish(
            self.make_cloud_msg(
                all_cloud_points,
                self.fixed_frame
            )
        )

        base_map = {
            "scene_id": "fetch_small_house_3dgems",
            "frame_id": self.fixed_frame,
            "camera_frame": camera_frame,
            "camera_pose": T_map_camera.tolist(),
            "source": "fetch_config_bbox_with_auto_adjust",
            "num_objects": len(objects),
            "objects": objects
        }

        multi_map = dict(base_map)
        multi_map["map_type"] = "fetch_multi_object_map"

        self.save_json(
            self.multi_object_json,
            multi_map
        )

        affordance_map = dict(base_map)
        affordance_map["map_type"] = "fetch_affordance_object_map"
        affordance_map["config_path"] = self.config_path

        self.save_json(
            self.affordance_object_json,
            affordance_map
        )

        lines = [
            "",
            "Updated Fetch affordance object map:",
            "  {}".format(self.affordance_object_json),
            "Frame: {}".format(self.fixed_frame),
            "Num objects: {}".format(len(objects)),
            "Total points: {}".format(len(all_cloud_points))
        ]

        for obj in objects:
            c = obj["center_3d"]

            lines.append(
                "  id={}, label={}, source={}, affordance={}, trav={}, policy={}, center=({:.3f}, {:.3f}, {:.3f}), points={}, bbox_valid={}/{}".format(
                    obj["object_id"],
                    obj["label"],
                    obj["source"],
                    obj["affordance"],
                    obj["traversability"],
                    obj["nav_policy"],
                    c[0],
                    c[1],
                    c[2],
                    obj["num_points"],
                    obj["bbox_valid_pixels"],
                    obj["bbox_total_pixels"]
                )
            )

        rospy.loginfo_throttle(
            1.0,
            "\n".join(lines)
        )


if __name__ == "__main__":
    rospy.init_node("fetch_affordance_object_map_builder")

    node = FetchAffordanceObjectMapBuilder()

    rospy.spin()
