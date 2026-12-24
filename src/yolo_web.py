"""YOLOv3-tiny Object Detection Web App (Streamlit + OpenCV DNN).

Run locally or on Render:
    streamlit run src/yolo_web.py --server.port $PORT --server.address 0.0.0.0 --server.headless true

For local desktop mode using full YOLOv3 (Image / Video / Webcam), run:
    python src/yolo_desktop.py

Original untouched script is preserved in:
    archive/originals/yolo_web_original.py
"""

import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent

WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", BASE_DIR / "weights" / "yolov3-tiny.weights"))
CONFIG_PATH = Path(os.getenv("YOLO_CFG_PATH", BASE_DIR / "configs" / "yolov3-tiny.cfg"))
NAMES_PATH = Path(os.getenv("YOLO_NAMES_PATH", BASE_DIR / "configs" / "custom.names.txt"))

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.3"))
NMS_SCORE_THRESHOLD = float(os.getenv("NMS_SCORE_THRESHOLD", "0.4"))
NMS_IOU_THRESHOLD = float(os.getenv("NMS_IOU_THRESHOLD", "0.6"))


@st.cache_resource
def load_model(weights_path: str, config_path: str, names_path: str):
    """Load Darknet YOLOv3-tiny network, output layer names, class labels, and colors once."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Model config not found at: {config_path}")

    net = cv2.dnn.readNet(weights_path, config_path)

    classes = []
    if os.path.exists(names_path):
        with open(names_path, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]

    layer_names = net.getLayerNames()
    unconnected = np.array(net.getUnconnectedOutLayers()).flatten()
    output_layers = [layer_names[int(i) - 1] for i in unconnected]

    rng = np.random.default_rng(42)
    colors = rng.uniform(0, 255, size=(len(classes) + 100, 3))
    return net, output_layers, classes, colors


def detect_objects(frame: np.ndarray, net, output_layers, classes, colors):
    """Run YOLOv3-tiny OpenCV DNN object detection on a BGR image (logic preserved)."""
    annotated = frame.copy()
    h_w, w_w, _ = annotated.shape

    blob_w = cv2.dnn.blobFromImage(annotated, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
    net.setInput(blob_w)
    outs_w = net.forward(output_layers)

    class_ids_w, confidences_w, boxes_w = [], [], []
    for out in outs_w:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = scores[class_id]
            if confidence > CONFIDENCE_THRESHOLD:
                cx, cy = int(detection[0] * w_w), int(detection[1] * h_w)
                ww, wh = int(detection[2] * w_w), int(detection[3] * h_w)
                boxes_w.append([int(cx - ww / 2), int(cy - wh / 2), ww, wh])
                confidences_w.append(float(confidence))
                class_ids_w.append(class_id)

    indexes_w = cv2.dnn.NMSBoxes(boxes_w, confidences_w, NMS_SCORE_THRESHOLD, NMS_IOU_THRESHOLD)
    kept_indexes = set(np.array(indexes_w).flatten().tolist()) if len(indexes_w) > 0 else set()
    counts = {}

    for i in range(len(boxes_w)):
        if i in kept_indexes:
            x, y, w, h = boxes_w[i]
            c_id = class_ids_w[i]
            lbl = str(classes[c_id]) if c_id < len(classes) and classes[c_id] != "" else f"Object-{c_id}"

            cv2.rectangle(annotated, (x, y), (x + w, y + h), colors[c_id], 2)
            cv2.putText(
                annotated,
                f"{lbl} {round(confidences_w[i], 2)}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            counts[lbl] = counts.get(lbl, 0) + 1

    return annotated, counts


def render_result(image_bytes: bytes, net, output_layers, classes, colors):
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not decode the image. Please try another file.")
        return

    with st.spinner("Running YOLOv3-tiny detection..."):
        annotated, counts = detect_objects(frame, net, output_layers, classes, colors)

    c1, c2 = st.columns([3, 1])
    with c1:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    with c2:
        st.subheader("Counts")
        if counts:
            for obj, cnt in counts.items():
                st.write(f"**{obj}**: {cnt}")
        else:
            st.write("No objects detected.")


def main():
    st.set_page_config(page_title="YOLOv3-tiny Object Detection", layout="wide")
    st.title("YOLOv3-tiny Object Detection App")
    st.write("Upload an image or use your browser camera to detect objects.")

    try:
        net, output_layers, classes, colors = load_model(
            str(WEIGHTS_PATH), str(CONFIG_PATH), str(NAMES_PATH)
        )
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "Ensure `weights/yolov3-tiny.weights`, `configs/yolov3-tiny.cfg`, and "
            "`configs/custom.names.txt` are present (or set `YOLO_WEIGHTS_PATH`, "
            "`YOLO_CFG_PATH`, and `YOLO_NAMES_PATH`)."
        )
        return

    if len(classes) == 0:
        st.warning("Class names file not found or empty; falling back to generic object labels.")

    upload_tab, camera_tab = st.tabs(["Upload Image", "Camera Input"])

    with upload_tab:
        uploaded_file = st.file_uploader("Upload an Image...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            render_result(uploaded_file.getvalue(), net, output_layers, classes, colors)

    with camera_tab:
        camera_image = st.camera_input("Take a picture")
        if camera_image is not None:
            render_result(camera_image.getvalue(), net, output_layers, classes, colors)


if __name__ == "__main__":
    main()
