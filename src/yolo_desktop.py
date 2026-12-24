"""Local Desktop YOLOv3 Object Detection Script (Image, Video, Live Webcam).

Adapted from archive/originals/yolo_web_original.py (console mode only),
updated with project-relative paths and the custom.names.txt fix.
Detection logic is unchanged from the original script.
"""

import os
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = BASE_DIR / "weights" / "yolov3.weights"
CONFIG_PATH = BASE_DIR / "configs" / "yolov3.cfg.txt"
NAMES_PATH = BASE_DIR / "configs" / "custom.names.txt"

# Loading the YOLOv3 Model
if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(f"Model weights not found at: {WEIGHTS_PATH}")
if not CONFIG_PATH.exists():
    raise FileNotFoundError(f"Model config not found at: {CONFIG_PATH}")

net = cv2.dnn.readNet(str(WEIGHTS_PATH), str(CONFIG_PATH))

# Loading the Class Labels
classes = []
if NAMES_PATH.exists():
    with open(NAMES_PATH, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]

# Getting output layer names
layer_names = net.getLayerNames()
output_layers = [layer_names[int(i) - 1] for i in np.array(net.getUnconnectedOutLayers()).flatten()]

# Assigning colors
colors = np.random.uniform(0, 255, size=(len(classes) + 100, 3))

# Setting Font and Time
font = cv2.FONT_HERSHEY_PLAIN
starting_time = time.time()
frame_id = 0

print("Select input type")
print("1. Image")
print("2. Video")
print("3. Camera (Live)")
choice = input("Enter choice (1/2/3): ")

if choice == "1":
    image_path = input(f"Enter image path (e.g., {BASE_DIR / 'test_media' / 'car.jpeg'}): ").strip()
    frame = cv2.imread(image_path)
    video_mode = False
elif choice == "2":
    video_path = input("Enter video path: ").strip()
    cap = cv2.VideoCapture(video_path)
    video_mode = True
elif choice == "3":
    cap = cv2.VideoCapture(0)
    video_mode = True
else:
    print("Invalid choice")
    raise SystemExit(1)

while True:
    if video_mode:
        ret, frame = cap.read()
        if not ret:
            break

    if frame is None:
        print("\nError: Could not load image or video frame!")
        break

    frame_id += 1
    height, width, channels = frame.shape

    blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids = []
    confidences = []
    boxes = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = scores[class_id]
            if confidence > 0.3:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.6)
    kept_indexes = set(np.array(indexes).flatten().tolist()) if len(indexes) > 0 else set()
    object_counts = {}

    for i in range(len(boxes)):
        if i in kept_indexes:
            x, y, w, h = boxes[i]
            if class_ids[i] < len(classes):
                label = str(classes[class_ids[i]])
            else:
                label = f"Object-{class_ids[i]}"

            confidence = confidences[i]
            color = colors[class_ids[i]]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label + " " + str(round(confidence, 2)), (x, y - 10), font, 1, (255, 255, 255), 2)
            object_counts[label] = object_counts.get(label, 0) + 1

    y_offset = 60
    for obj, count in object_counts.items():
        cv2.putText(frame, f"{obj}: {count}", (10, y_offset), font, 1.5, (0, 255, 0), 2)
        y_offset += 30

    print("Objects Detected: ", object_counts)
    cv2.imshow("YOLO Object Detection", frame)
    key = cv2.waitKey(0 if not video_mode else 1)

    if key == 27:
        break
    if not video_mode:
        break

if video_mode:
    cap.release()
cv2.destroyAllWindows()
