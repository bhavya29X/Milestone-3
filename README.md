# RoadScan — road damage detection (ASKR166 Milestone 3)

Bhavyakumar Shah · A00091575

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/bhavya29X/Milestone-3?quickstart=1)

RoadScan is a Flask web app that finds road damage in a photo. It runs a trained Faster R-CNN ResNet50-FPN model on the CPU and marks four damage types: longitudinal cracks, transverse cracks, alligator cracks and potholes.

## Run it in the browser (GitHub Codespaces)

1. Click **Open in GitHub Codespaces** above, then **Create new codespace**. You need to be signed in to GitHub.
2. Wait for setup to finish. The first start takes a few minutes while it installs PyTorch and rebuilds the model file.
3. The app starts by itself in a terminal named `roadscan`. When it prints `Running on http://0.0.0.0:5000`, the page opens in a new browser tab.
4. If no tab opens (for example, a pop-up blocker stopped it), open the **Ports** tab at the bottom, find port **5000 (RoadScan web app)** and click the globe icon.
5. Upload a JPG or PNG road photo (up to 8 MB) and press **Detect road damage**.

To restart the app by hand, run this in the Codespace terminal:

```bash
cd road_damage_app && HOST=0.0.0.0 PORT=5000 python app.py
```

## What is in this repository

| Path | Contents |
|---|---|
| `road_damage_app/` | The web app: `app.py`, `inference.py`, the page in `templates/`, fonts in `static/`, tests, and its own README |
| `road_damage_app/model_parts/` | The trained checkpoint split into small parts with a SHA-256 checksum, because GitHub refuses files over 100 MB. `assemble_model.py` rebuilds `ResNet50_best.pth` from them |
| `report/` | The five-page report on how the application works, in Word and PDF |
| `.devcontainer/` | The Codespaces setup: Python 3.12, the pinned CPU packages, model rebuild and app start |

Running on your own computer instead is covered in [road_damage_app/README.md](road_damage_app/README.md). Run `python assemble_model.py` once in that folder to rebuild the model file.

Educational inspection prototype. Predictions may miss damage or produce false alarms; confirm findings through human inspection.
