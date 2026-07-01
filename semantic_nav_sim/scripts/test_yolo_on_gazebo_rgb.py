#!/usr/bin/env python3
import os
import argparse
import cv2

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_rgbd/rgb/000080.png",
        help="input RGB image"
    )

    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model path, e.g. yolov8l-world.pt or yolov8n.pt"
    )

    parser.add_argument(
        "--out",
        default="outputs/gazebo_fetch_semantic/test_yolo_000080.jpg",
        help="output visualization image"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="confidence threshold"
    )

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("Image:", args.image)
    print("Model:", args.model)

    model = YOLO(args.model)

    # 如果是 YOLO-World，可以设置开放词表类别
    if "world" in os.path.basename(args.model).lower():
        classes = [
            "chair", "table", "sofa", "couch", "bed",
            "cabinet", "drawer", "dresser", "plant",
            "lamp", "door", "box", "ball", "basketball",
            "tv", "screen", "shelf", "counter", "stool"
        ]
        model.set_classes(classes)
        print("Using YOLO-World classes:")
        print(classes)

    results = model.predict(
        source=args.image,
        conf=args.conf,
        verbose=True
    )

    img = cv2.imread(args.image)

    if img is None:
        raise RuntimeError(f"Failed to read image: {args.image}")

    result = results[0]

    print("\nDetections:")

    if result.boxes is None or len(result.boxes) == 0:
        print("No detections.")
    else:
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().item())
            conf = float(box.conf[0].cpu().item())
            label = result.names[cls_id]

            x1, y1, x2, y2 = map(int, xyxy)

            print(f"  {label:15s} conf={conf:.3f} box=({x1},{y1},{x2},{y2})")

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"{label} {conf:.2f}",
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

    cv2.imwrite(args.out, img)

    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
