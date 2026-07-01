#!/usr/bin/env python3
import os
import math
import yaml
import rospy
import tf


def yaw_from_quat(q):
    _, _, yaw = tf.transformations.euler_from_quaternion(q)
    return yaw


def main():
    rospy.init_node("record_fetch_pose")

    pose_name = rospy.get_param("~pose_name", "start")
    fixed_frame = rospy.get_param("~fixed_frame", "map")
    base_frame = rospy.get_param("~base_frame", "base_link")

    out_file = rospy.get_param(
        "~out_file",
        os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml")
    )

    listener = tf.TransformListener()

    rospy.loginfo("Waiting for TF: %s -> %s", fixed_frame, base_frame)
    listener.waitForTransform(
        fixed_frame,
        base_frame,
        rospy.Time(0),
        rospy.Duration(10.0)
    )

    trans, rot = listener.lookupTransform(
        fixed_frame,
        base_frame,
        rospy.Time(0)
    )

    x = float(trans[0])
    y = float(trans[1])
    yaw = float(yaw_from_quat(rot))

    data = {}

    if os.path.exists(out_file):
        with open(out_file, "r") as f:
            loaded = yaml.safe_load(f)
            if loaded is not None:
                data = loaded

    if "poses" not in data:
        data["poses"] = {}

    data["poses"][pose_name] = {
        "frame_id": fixed_frame,
        "x": x,
        "y": y,
        "yaw": yaw
    }

    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    with open(out_file, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)

    rospy.loginfo("Saved pose '%s' to %s", pose_name, out_file)
    rospy.loginfo("%s: frame=%s, x=%.4f, y=%.4f, yaw=%.4f rad", pose_name, fixed_frame, x, y, yaw)

    print("")
    print("Saved pose:")
    print("  name:", pose_name)
    print("  frame:", fixed_frame)
    print("  x:", x)
    print("  y:", y)
    print("  yaw:", yaw)
    print("")
    print("File:", out_file)


if __name__ == "__main__":
    main()
