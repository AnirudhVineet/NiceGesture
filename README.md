# Nice Gesture

Real-time hand gesture recognition using a YOLOv8 image classifier and a webcam.

Out of the box the project knows seven gestures: `Fist`, `Palm`, `Peace`, `Thumbs_Up`, `Thumbs_Down`, `Middle_Finger`, and a `Test` placeholder class. You can drop in your own gesture classes by recapturing data.

## How it works

The pipeline has three scripts:

| Script | Purpose |
| --- | --- |
| `train.py` | Captures gesture images from your webcam into `Gestures/<gesture_name>/`. Press `c` to capture a frame, `q` to quit. |
| `run.py` | Trains a YOLOv8 classification model (`yolov8n-cls.pt`) on the `Gestures/` dataset. |
| `main.py` | Loads the trained weights and runs live inference on the webcam feed, drawing the predicted gesture and confidence on each frame. |

Datasets and training outputs are **not** included in the repo (see `.gitignore`); you generate them locally.

## Requirements

- Python 3.9+
- A webcam
- (Optional) An NVIDIA GPU with CUDA for faster training. CPU works for inference.

Install the dependencies:

```bash
pip install ultralytics opencv-python
```

`ultralytics` will pull in PyTorch automatically. If you want a CUDA build, install PyTorch from https://pytorch.org/get-started/locally/ first.

## Usage

### 1. Capture your own gesture dataset

Edit `train.py` and set `gesture_name` to the label you want to record, then run:

```bash
python train.py
```

A webcam window opens. Press `c` to save the current frame into `Gestures/<gesture_name>/`, `q` to exit. Repeat for each gesture class, aiming for at least ~100 varied images per class (different lighting, angles, distances).

Your folder should end up looking like:

```
Gestures/
  Fist/
  Palm/
  Peace/
  ...
```

### 2. Train the classifier

```bash
python run.py
```

This trains for 20 epochs at 224x224 on the `Gestures/` dataset. Switch `device="cuda"` to `device="cpu"` in `run.py` if you don't have a GPU. Results land in `runs/classify/trainN/`, with the best weights at `runs/classify/trainN/weights/best.pt`.

### 3. Run live inference

Update the model path in `main.py` to point at the `best.pt` from your latest training run, then:

```bash
python main.py
```

A window opens showing the webcam feed with the predicted gesture and confidence overlaid. Press `q` to quit.

## Notes

- The dataset (`Gestures/`, `Gestures_split/`) and per-run batch visualizations are excluded from version control — they contain personal hand images and are easy to regenerate.
- `main.py` resizes frames to 224x224 to match the training resolution; if you change `imgsz` in `run.py`, update `main.py` accordingly.
