# 15-Day ML Internship Project — YOLO Object Detection System

A 15-day Machine Learning with Python internship repository featuring a **YOLOv3-tiny Object Detection web app** (**Streamlit** + **OpenCV DNN / Darknet**) optimized for Render's 512 MB Free tier, a **full YOLOv3 desktop script** (image, video, live webcam), and supporting ML mini-projects and fundamentals notebooks.

> **Important notes**
> - **No `git` commands have been run yet.** Initialize and push when you are ready.
> - **Missing file:** `tmdb_5000_credits.csv` (referenced by `notebooks/projects/movie_recommendation_system.ipynb`) was **not present** in the original folder. No fake data was created — add the original CSV to `datasets/tabular/tmdb_5000_credits.csv` before running that notebook.
> - **OpenCV version:** OpenCV `5.x` removed the Darknet `.weights`/`.cfg` importer. `requirements.txt` intentionally pins `opencv-python-headless>=4.8,<5`.
> - **Weights tracking:** `weights/yolov3-tiny.weights` (`33.79 MB`) is **kept in Git** via `!weights/yolov3-tiny.weights` in `.gitignore`. Larger weights (`yolov3.weights`, `yolov4.weights`, `kidney-50.pth`) remain excluded from Git.

---

## Folder Structure

```text
my_project/
├── .streamlit/
│   └── config.toml                 # Headless Streamlit config for deployment
├── configs/
│   ├── custom.names.txt            # 80 COCO class labels
│   ├── yolov3-tiny.cfg             # Darknet YOLOv3-tiny config (web app default)
│   ├── yolov3.cfg.txt              # Darknet YOLOv3 config (desktop script)
│   └── yolov4.cfg.txt              # Darknet YOLOv4 config (kept per request)
├── datasets/
│   ├── kidney_stone/               # CT scan dataset (split & filenames unchanged; gitignored)
│   │   ├── Train/                  # Kidney_stone: 625 | Normal: 828
│   │   └── Test/                   # Kidney_stone: 165 | Normal: 181
│   └── tabular/
│       ├── HeartDisease.csv
│       └── tmdb_5000_movies.csv    # (tmdb_5000_credits.csv is missing)
├── notebooks/
│   ├── yolo/
│   │   ├── yolov3_detection.ipynb  # Console-mode YOLOv3 notebook
│   │   └── yolov3_web_app.ipynb    # Original Streamlit generator notebook
│   ├── projects/
│   │   ├── heart_disease_prediction.ipynb
│   │   ├── kidney_stone_detection.ipynb
│   │   └── movie_recommendation_system.ipynb
│   └── fundamentals/
│       ├── day02_python_oop_args.ipynb
│       ├── logistic_regression_basics.ipynb
│       ├── ml_evaluation_measures.ipynb
│       └── ml_libraries_practice.ipynb
├── outputs/                        # Detection outputs (gitignored; e.g., car_detected_tiny.jpg)
├── src/
│   ├── yolo_web.py                 # Deployed Streamlit app (default: YOLOv3-tiny)
│   └── yolo_desktop.py             # Local desktop script (full YOLOv3: image / video / webcam)
├── test_media/
│   └── car.jpeg                    # Sample image for verification
├── weights/
│   ├── yolov3-tiny.weights         # 33.79 MB — committed to Git (web app default)
│   ├── yolov3.weights              # 236.52 MB — gitignored (local desktop script)
│   ├── yolov4.weights              # 245.78 MB — gitignored (kept per request)
│   └── kidney-50.pth               # 293.81 MB — gitignored (Kidney Stone checkpoint)
├── archive/                        # Preserved duplicates, empty notebooks, checkpoints, originals
│   ├── checkpoints/
│   ├── duplicates/
│   ├── originals/
│   │   └── yolo_web_original.py    # Untouched original desktop + web script
│   ├── unused_empty/
│   └── unused_scripts/
│       └── download_weights.py     # Archived Release downloader (no longer needed)
├── .env.example                    # Example environment variable overrides
├── .gitignore                      # Excludes large weights, datasets/kidney_stone/, docs/, archive/, etc.
├── .python-version                 # 3.14.4 (matches tested Conda env)
├── README.md
├── render.yaml                     # Render Blueprint configuration
├── requirements.txt                # Lean deployment deps (Streamlit + OpenCV DNN)
└── requirements-notebooks.txt      # Optional notebook deps (includes CPU-only PyTorch)
```

---

## Models Used

| Entry Point | Default Model | Config | Weights | Input Modes |
|---|---|---|---|---|
| `src/yolo_web.py` | **YOLOv3-tiny** | `configs/yolov3-tiny.cfg` | `weights/yolov3-tiny.weights` (33.79 MB) | Browser image upload & camera input |
| `src/yolo_desktop.py` | **YOLOv3 (full)** | `configs/yolov3.cfg.txt` | `weights/yolov3.weights` (236.52 MB) | Local image, video & live webcam |

Both scripts use OpenCV DNN (`cv2.dnn.readNet`) with the same detection logic (`320×320` blob, scale `0.00392`, confidence `0.3`, NMS `0.4`/`0.6`) and all 80 COCO labels from `configs/custom.names.txt`. The original untouched script is preserved in `archive/originals/yolo_web_original.py`.

---

## Running Locally

### 1. Activate the tested environment (or install deps)
```bash
conda activate test
# Or in a fresh venv:
pip install -r requirements.txt
```
*(For the other internship notebooks, also install `pip install -r requirements-notebooks.txt`.)*

### 2. Streamlit Web App (YOLOv3-tiny)
```bash
streamlit run src/yolo_web.py
```

### 3. Local Desktop Script (Full YOLOv3)
```bash
python src/yolo_desktop.py
```

---

## Deploying to Render

This app uses **Streamlit** (not Flask), so **`gunicorn` is not required**. Because OpenCV DNN runs YOLOv3-tiny directly, **`torch` is not required** in `requirements.txt`. Because `weights/yolov3-tiny.weights` is committed directly to the repo, **no external download step or GitHub Release is needed**.

- **Python Version:** `3.14.4` (set in `.python-version` and `render.yaml`)
- **Build Command:**
  ```text
  pip install -r requirements.txt
  ```
- **Start Command:**
  ```text
  streamlit run src/yolo_web.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
  ```
- **Health Check Path:** `/_stcore/health` (configured in `render.yaml`)
- **Environment Variables (defaults set in `render.yaml` and `.env.example`):**
  - `YOLO_WEIGHTS_PATH=weights/yolov3-tiny.weights`
  - `YOLO_CFG_PATH=configs/yolov3-tiny.cfg`
  - `YOLO_NAMES_PATH=configs/custom.names.txt`
  - `CONFIDENCE_THRESHOLD=0.3` (optional)
  - `NMS_THRESHOLD=0.6` (optional)

> Note: If Render does not yet offer prebuilt wheels for a package on Python `3.14.4`, you can change `.python-version` and `PYTHON_VERSION` in `render.yaml` to `3.12` or `3.13`.

---

## Peak Memory & Model Benchmark (`test_media/car.jpeg`)

Measured in isolated subprocesses using the tested Conda `test` environment (`Python 3.14.4`, `streamlit 1.58.0`, `opencv 4.13.0`, `numpy 2.4.6`) with `320×320`, conf `0.3`, NMS `0.4`/`0.6`:

| Metric | YOLOv3-tiny (**web app default**) | YOLOv3 (desktop script) |
|---|---:|---:|
| Weights size | `33.79 MB` | `236.52 MB` |
| Config size | `1.87 KB` | `8.15 KB` |
| Baseline RSS (imports) | `66.3 MB` | `66.3 MB` |
| After model load RSS | `103.1 MB` | `306.6 MB` |
| **Peak RSS (load + 1 detection)** | **`185.1 MB`** | **`966.0 MB`** |
| Model load time | `0.10 s` | `1.11 s` |
| Inference time | `0.28 s` | `2.81 s` |
| Detections on `car.jpeg` | `{'car': 14, 'traffic light': 2}` | `{'truck': 3, 'car': 15, 'person': 3, 'traffic light': 1}` |
| **Fits Render Free (512 MB RAM)?** | **Yes (~185 MB peak)** | **No (~966 MB peak)** |

- **Note:** System Python (`cv2 5.1.0`) fails with `Darknet importer has been removed`, which is why `requirements.txt` pins `opencv-python-headless>=4.8,<5`.

---

## Known Issues / Limitations

- **`tmdb_5000_credits.csv` is missing:** Required by `notebooks/projects/movie_recommendation_system.ipynb`. Add the genuine dataset file to `datasets/tabular/tmdb_5000_credits.csv` before running it.
- **`yolov4.weights` / `yolov4.cfg.txt`:** Kept in `weights/` and `configs/` as requested, though not currently used by any script or notebook.
- **No API keys or secrets** were found in the project.
