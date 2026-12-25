"""YOLO Object Detection Web App (Streamlit + OpenCV DNN).

Defaults to YOLOv3-tiny so Render's free tier stays within memory limits.
Set YOLO_MODEL=yolov3 (env variable or st.secrets) to use full YOLOv3 with
configs/yolov3.cfg.txt. If weights/yolov3.weights is missing, it is downloaded
from YOLO_WEIGHTS_URL and cached on disk.

Run locally or on Render:
    streamlit run src/yolo_web.py --server.port $PORT --server.address 0.0.0.0 --server.headless true

For local desktop mode using full YOLOv3 (Image / Video / Webcam), run:
    python src/yolo_desktop.py

Original untouched script is preserved in:
    archive/originals/yolo_web_original.py
"""

import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "yolov3-tiny"
DEFAULT_NAMES_PATH = BASE_DIR / "configs" / "custom.names.txt"
MIN_EXPECTED_BYTES = 1024 * 1024  # Sanity check: reject tiny HTML error pages
DOWNLOAD_CHUNK_BYTES = 256 * 1024

MODEL_PRESETS = {
    "yolov3-tiny": {
        "label": "YOLOv3-tiny",
        "weights": BASE_DIR / "weights" / "yolov3-tiny.weights",
        "config": BASE_DIR / "configs" / "yolov3-tiny.cfg",
    },
    "yolov3": {
        "label": "YOLOv3",
        "weights": BASE_DIR / "weights" / "yolov3.weights",
        "config": BASE_DIR / "configs" / "yolov3.cfg.txt",
    },
}

_DOWNLOAD_LOCK = threading.Lock()

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.3"))
NMS_SCORE_THRESHOLD = float(os.getenv("NMS_SCORE_THRESHOLD", "0.4"))
NMS_IOU_THRESHOLD = float(os.getenv("NMS_IOU_THRESHOLD", "0.6"))


def get_setting(name: str, default: str = "") -> str:
    """Read a config value from environment variables first, then st.secrets."""
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()

    try:
        secret_val = st.secrets.get(name)
    except Exception:
        secret_val = None

    if secret_val is not None and str(secret_val).strip() != "":
        return str(secret_val).strip()

    return default


def resolve_model_config() -> dict:
    """Resolve model preset, file paths, and optional download URL."""
    model_key = get_setting("YOLO_MODEL", DEFAULT_MODEL).lower()
    if model_key not in MODEL_PRESETS:
        supported = ", ".join(MODEL_PRESETS.keys())
        raise ValueError(f"Unsupported YOLO_MODEL '{model_key}'. Choose one of: {supported}.")

    preset = MODEL_PRESETS[model_key]
    weights_override = get_setting("YOLO_WEIGHTS_PATH")
    config_override = get_setting("YOLO_CFG_PATH")
    names_override = get_setting("YOLO_NAMES_PATH")

    return {
        "model_key": model_key,
        "label": preset["label"],
        "weights_path": Path(weights_override) if weights_override else preset["weights"],
        "config_path": Path(config_override) if config_override else preset["config"],
        "names_path": Path(names_override) if names_override else DEFAULT_NAMES_PATH,
        "weights_url": get_setting("YOLO_WEIGHTS_URL"),
    }


def has_valid_weights(weights_path: Path) -> bool:
    """Return True if weights_path exists and meets the minimum expected size."""
    return weights_path.exists() and weights_path.stat().st_size >= MIN_EXPECTED_BYTES


def download_weights(url: str, destination: Path, progress_callback=None) -> None:
    """Download weights to destination atomically, reporting progress via callback."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "yolov3-web-downloader/1.0"})
    downloaded = 0
    last_reported_pct = -1
    last_reported_mb = -1

    try:
        with urllib.request.urlopen(req, timeout=180) as response, open(tmp_path, "wb") as out:
            content_length = response.headers.get("Content-Length", "")
            total_bytes = int(content_length) if content_length.isdigit() else 0

            while True:
                chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)

                if progress_callback is not None:
                    downloaded_mb = downloaded / (1024 * 1024)
                    if total_bytes > 0:
                        pct = min(downloaded / total_bytes, 1.0)
                        pct_int = int(pct * 100)
                        if pct_int != last_reported_pct:
                            total_mb = total_bytes / (1024 * 1024)
                            progress_callback(
                                pct,
                                f"Downloading YOLOv3 weights... {downloaded_mb:.1f} / {total_mb:.1f} MB ({pct_int}%)",
                            )
                            last_reported_pct = pct_int
                    else:
                        mb_int = int(downloaded_mb)
                        if mb_int != last_reported_mb:
                            progress_callback(
                                0.0,
                                f"Downloading YOLOv3 weights... {downloaded_mb:.1f} MB",
                            )
                            last_reported_mb = mb_int
    except urllib.error.HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Network error: {exc.reason}") from exc
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    size_bytes = tmp_path.stat().st_size
    if size_bytes < MIN_EXPECTED_BYTES:
        tmp_path.unlink()
        raise RuntimeError(
            f"Downloaded file is unexpectedly small ({size_bytes} bytes). "
            "Verify that YOLO_WEIGHTS_URL points directly to the weights file."
        )

    tmp_path.replace(destination)


@st.cache_resource
def load_model(weights_path: str, config_path: str, names_path: str):
    """Load Darknet YOLO network, output layer names, class labels, and colors once."""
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
    """Run YOLO OpenCV DNN object detection on a BGR image (logic preserved)."""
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


def render_result(image_bytes: bytes, net, output_layers, classes, colors, model_label: str = "YOLO"):
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not decode the image. Please try another file.")
        return

    with st.spinner(f"Running {model_label} detection..."):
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
    try:
        cfg = resolve_model_config()
    except ValueError as exc:
        st.set_page_config(page_title="YOLO Object Detection", layout="wide")
        st.error(str(exc))
        return

    model_key = cfg["model_key"]
    model_label = cfg["label"]
    weights_path = cfg["weights_path"]
    config_path = cfg["config_path"]
    names_path = cfg["names_path"]
    weights_url = cfg["weights_url"]

    st.set_page_config(page_title=f"{model_label} Object Detection", layout="wide")
    st.title(f"{model_label} Object Detection App")
    st.write("Upload an image or use your browser camera to detect objects.")

    if model_key == "yolov3" and not has_valid_weights(weights_path):
        with _DOWNLOAD_LOCK:
            if not has_valid_weights(weights_path):
                if not weights_url:
                    st.error(f"Model weights not found at: {weights_path}")
                    st.info(
                        "Set `YOLO_WEIGHTS_URL` (environment variable or `st.secrets`) "
                        f"to download `yolov3.weights`, or place it at `{weights_path}`."
                    )
                    return

                progress_bar = st.progress(0.0, text="Downloading YOLOv3 weights...")
                try:
                    download_weights(
                        weights_url,
                        weights_path,
                        progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
                    )
                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"Failed to download YOLOv3 weights: {exc}")
                    return
                progress_bar.empty()
                st.success(f"Downloaded YOLOv3 weights to `{weights_path}`.")

    try:
        net, output_layers, classes, colors = load_model(
            str(weights_path), str(config_path), str(names_path)
        )
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            f"Ensure `{weights_path}`, `{config_path}`, and `{names_path}` are present "
            "(or set `YOLO_WEIGHTS_PATH`, `YOLO_CFG_PATH`, and `YOLO_NAMES_PATH`)."
        )
        return

    if len(classes) == 0:
        st.warning("Class names file not found or empty; falling back to generic object labels.")

    upload_tab, camera_tab = st.tabs(["Upload Image", "Camera Input"])

    with upload_tab:
        uploaded_file = st.file_uploader("Upload an Image...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            render_result(uploaded_file.getvalue(), net, output_layers, classes, colors, model_label)

    with camera_tab:
        camera_image = st.camera_input("Take a picture")
        if camera_image is not None:
            render_result(camera_image.getvalue(), net, output_layers, classes, colors, model_label)


if __name__ == "__main__":
    main()
