#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import rospy

from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


class FetchAffordanceMarkerPublisher:
    def __init__(self):
        # 读取哪个 affordance object map 文件
        self.map_json = os.path.expanduser(
            rospy.get_param(
                "~map_json",
                "~/fetch_ws/src/fetch_semantic_nav/output/fetch_affordance_object_map.json"
            )
        )

        # 默认发布到 map 坐标系
        self.default_frame = rospy.get_param("~frame_id", "map")

        # 发布频率
        self.rate_hz = float(rospy.get_param("~rate", 1.0))

        # MarkerArray 发布器
        self.pub = rospy.Publisher(
            "/fetch_semantic_nav/affordance_markers",
            MarkerArray,
            queue_size=1,
            latch=True
        )

        rospy.loginfo("FetchAffordanceMarkerPublisher started.")
        rospy.loginfo("Map json: %s", self.map_json)
        rospy.loginfo("Marker topic: /fetch_semantic_nav/affordance_markers")

    def color_from_affordance(self, affordance):
        """
        根据 affordance 返回 RGBA 颜色。
        """
        affordance = str(affordance).lower()

        if affordance == "obstacle":
            return 1.0, 0.1, 0.1, 0.9

        if affordance == "target":
            return 0.1, 1.0, 0.1, 0.9

        if affordance == "movable":
            return 1.0, 0.8, 0.1, 0.9

        return 0.6, 0.6, 0.6, 0.9

    def make_delete_all_marker(self):
        """
        清空旧 marker，避免 object 数量变化后 RViz 残留旧标记。
        """
        marker = Marker()
        marker.action = Marker.DELETEALL
        return marker

    def make_sphere_marker(self, obj, frame_id, marker_id):
        """
        在 object 的 center_3d 位置放一个小球。
        """
        marker = Marker()

        marker.header.frame_id = frame_id
        marker.header.stamp = rospy.Time.now()

        marker.ns = "fetch_affordance_object_center"
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        c = obj["center_3d"]

        marker.pose.position.x = float(c[0])
        marker.pose.position.y = float(c[1])
        marker.pose.position.z = float(c[2])

        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.22
        marker.scale.y = 0.22
        marker.scale.z = 0.22

        r, g, b, a = self.color_from_affordance(
            obj.get("affordance", "unknown")
        )

        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = a

        return marker

    def make_text_marker(self, obj, frame_id, marker_id):
        """
        在 object 上方显示文字：
        label / affordance / nav_policy
        """
        marker = Marker()

        marker.header.frame_id = frame_id
        marker.header.stamp = rospy.Time.now()

        marker.ns = "fetch_affordance_object_text"
        marker.id = marker_id
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD

        c = obj["center_3d"]

        marker.pose.position.x = float(c[0])
        marker.pose.position.y = float(c[1])
        marker.pose.position.z = float(c[2]) + 0.45

        marker.pose.orientation.w = 1.0

        marker.scale.z = 0.22

        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        marker.text = "{}\n{}\n{}".format(
            obj.get("label", "unknown"),
            obj.get("affordance", "unknown"),
            obj.get("nav_policy", "unknown")
        )

        return marker

    def make_line_marker(self, obj, frame_id, marker_id):
        """
        从 object center 向文字方向画一条短线，方便看文字属于哪个 object。
        """
        marker = Marker()

        marker.header.frame_id = frame_id
        marker.header.stamp = rospy.Time.now()

        marker.ns = "fetch_affordance_object_line"
        marker.id = marker_id
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD

        c = obj["center_3d"]

        p1 = Point()
        p1.x = float(c[0])
        p1.y = float(c[1])
        p1.z = float(c[2])

        p2 = Point()
        p2.x = float(c[0])
        p2.y = float(c[1])
        p2.z = float(c[2]) + 0.40

        marker.points.append(p1)
        marker.points.append(p2)

        marker.scale.x = 0.03

        r, g, b, a = self.color_from_affordance(
            obj.get("affordance", "unknown")
        )

        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = a

        return marker

    def load_map(self):
        """
        从 JSON 文件读取 affordance object map。
        """
        if not os.path.exists(self.map_json):
            rospy.logwarn_throttle(
                2.0,
                "Map json not found: %s",
                self.map_json
            )
            return None

        try:
            with open(self.map_json, "r", encoding="utf-8") as f:
                return json.load(f)

        except Exception as e:
            rospy.logwarn_throttle(
                2.0,
                "Failed to read map json: %s",
                str(e)
            )
            return None

    def publish_once(self):
        data = self.load_map()

        if data is None:
            return

        frame_id = data.get("frame_id", self.default_frame)
        objects = data.get("objects", [])

        marker_array = MarkerArray()

        marker_array.markers.append(
            self.make_delete_all_marker()
        )

        marker_id = 0

        for obj in objects:
            marker_array.markers.append(
                self.make_sphere_marker(
                    obj,
                    frame_id,
                    marker_id
                )
            )
            marker_id += 1

            marker_array.markers.append(
                self.make_line_marker(
                    obj,
                    frame_id,
                    marker_id
                )
            )
            marker_id += 1

            marker_array.markers.append(
                self.make_text_marker(
                    obj,
                    frame_id,
                    marker_id
                )
            )
            marker_id += 1

        self.pub.publish(marker_array)

        rospy.loginfo_throttle(
            2.0,
            "Published %d affordance objects as markers in frame %s.",
            len(objects),
            frame_id
        )

    def spin(self):
        rate = rospy.Rate(self.rate_hz)

        while not rospy.is_shutdown():
            self.publish_once()
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("fetch_publish_affordance_markers")

    node = FetchAffordanceMarkerPublisher()

    node.spin()
