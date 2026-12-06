# Dengue Breeding Site Detector (YOLO11)

A web app that looks for possible mosquito breeding sites in a photo of a yard, rooftop or street. A user uploads a photo, the model detects containers and places where water can collect (such as tires, buckets, flower pot trays, discarded containers, open tanks and standing water), and the app lists what it found with a simple action for each item.

**Live demo:** [Try the app](https://bkouzgmuck2dwp5dprdyow.streamlit.app/)

> This is a learning and portfolio prototype trained on a small self-collected dataset. It finds possible breeding sites only. It cannot tell whether mosquito larvae are present, it can make mistakes, and it does not replace inspection or guidance from health authorities.

## Why this project

Dengue spreads through mosquitoes that breed in small amounts of still water. Common sites around homes are tires, buckets, plant saucers, discarded cups and coconut shells, open water tanks and air conditioner trays. Public health guidance generally recommends emptying, scrubbing, covering or removing such containers at least once a week. This app makes those places easier to spot from a phone photo.

## Features

- Upload one or more photos (JPG or PNG)
- Detects possible breeding sites and draws boxes on the photo
- Lists each type of item found, with a count and a suggested action
- Adjustable confidence threshold
- Download the results as a CSV file
- Works in a phone browser, with nothing to install

## How it works

1. The user uploads a photo of a yard, rooftop, street or building area.
2. A YOLO11 model detects containers and standing water in the photo.
3. The app counts the detections per class and shows what to do for each one, for example "empty and scrub it, then cover it tightly".
4. The app reminds the user to check the same places again every week.

## Classes

| Class | What it covers |
| --- | --- |
| tire | Old or discarded tires, dry or holding water |
| bucket_drum | Buckets, drums, basins and large plastic containers |
| flower_pot_tray | Flower pots, plant saucers, vases and AC drip trays |
| discarded_container | Cups, bottles, cans, tins, coconut shells and similar items |
| water_tank_open | Uncovered rooftop tanks and open water storage |
| standing_water | Visible still water in puddles, drains or containers |

Update this table to match the classes in your own dataset.

## Dataset and model

- **Images:** self-collected photos around homes, rooftops and streets: [number] images
- **Labeling:** bounding boxes in Roboflow, one box around every visible object
- **Preprocessing and augmentation:** Auto-Orient, resize to 640x640, flip, rotation (+/- 15 degrees), brightness
- **Model:** YOLO11n (Ultralytics), trained for up to 100 epochs with early stopping, batch size 8
- **Privacy:** photos were taken without people, faces or house number plates

### Results

| Metric | Value |
| --- | --- |
| Precision | [fill in] |
| Recall | [fill in] |
| mAP50 | [fill in] |
| mAP50-95 | [fill in] |

Add result images here:

```markdown
![Training results](results.png)
![Confusion matrix](confusion_matrix.png)
![Example detection](prediction.jpg)
```

## Tech stack

Python, Ultralytics YOLO11, PyTorch, Streamlit, Roboflow, Pandas, Pillow, OpenCV.

## Run it locally

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Your trained `best.pt` must be in the same folder as `app.py`.

## Train your own model

1. Label your photos in Roboflow with the rectangle tool and export the dataset in YOLOv11 format.
2. Unzip it into a `dataset` folder.
3. Train:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="dataset/data.yaml", epochs=100, patience=20, batch=8, imgsz=640, workers=0)
```

4. Copy `runs/detect/train/weights/best.pt` next to `app.py`.

## Deploy

The app is deployed on Streamlit Community Cloud from this repository. The repository contains `app.py`, `best.pt`, `requirements.txt` (Python packages) and `packages.txt` (system libraries needed by OpenCV).

## Known limitations

- Standing water is small, reflective and varied, so it is the hardest class and may be missed or wrongly detected.
- A small dataset means unusual containers can be missed, and some round objects may be confused with tires or buckets.
- The app finds possible breeding sites only. It cannot detect larvae or mosquitoes.
- Results depend on the photo: good light, a clear view and a reasonable distance work best.
- A person should always check the photo with boxes before acting on a result.

## What I learned

- Collecting a varied dataset (different places, light, dry and wet containers) matters more than the model choice.
- Small and unbalanced datasets give noisy metrics, so a separate set of test photos is essential.
- Some classes, like standing water, are much harder than others, and it is better to say so honestly than to hide it.
- Shipping a model involves many practical steps: label cleaning, deployment libraries, model files and Git.

## Next steps

- Collect more photos from different areas, seasons and weather, and balance the classes.
- Add more container types, such as AC trays and construction site items.
- Add a location and date to each report, and show problem areas on a map.
- Build a simple weekly checklist or reminder for households.

## Disclaimer

This project is for education and portfolio use. For dengue prevention and any health concern, follow the advice of your local health authority.
