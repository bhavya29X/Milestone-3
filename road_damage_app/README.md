# RoadScan — Milestone 3 deployment package
AI-assisted implementation for review, testing and adaptation. Model: Faster R-CNN ResNet50-FPN from ASKR166(1).ipynb. The supplied trained checkpoint is included; no retraining is required.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/bhavya29X/Milestone-3?quickstart=1)

## Run in the browser with GitHub Codespaces
Click the button above, then **Create new codespace**. Setup installs the packages, rebuilds the model and starts the app on port 5000, which opens in a new browser tab. If it doesn't open, use the **Ports** tab and click the globe icon next to port 5000. The repository's top-level README has step-by-step instructions.

## The model file
GitHub refuses files over 100 MB, so `ResNet50_best.pth` (166 MB) is stored in `model_parts/` as small parts (8 MB each) with a SHA-256 checksum. Run `python assemble_model.py` once in this folder to rebuild and verify it. Codespaces does this automatically.

## Windows setup (Python 3.12 recommended)
Open PowerShell in the folder containing app.py:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "from inference import Detector; Detector(); print('Model loaded')"
.\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:5000. Internet is needed for initial dependency installation, not inference. Keep config.json, classes.json and ResNet50_best.pth beside app.py. CPU versions are pinned to the versions used for the successful standalone inference check; the original exported versions were CUDA builds. Colab parity must establish whether this version difference affects outputs.

## macOS setup and Visual Studio Code
Open the `road_damage_app` folder in Visual Studio Code and install the Python extension (`ms-python.python`) when prompted. Then, in a terminal opened in this folder:

```bash
python3.13 -m venv .venv
./.venv/bin/python -m pip install -r requirements-macos.txt
./.venv/bin/python -c "from inference import Detector; Detector(); print('Model loaded')"
PORT=5001 ./.venv/bin/python app.py
```
Open http://127.0.0.1:5001. macOS AirPlay Receiver uses port 5000, so the port is read from the `PORT` environment variable (default 5000, as on Windows). To run from the editor instead, choose "RoadScan: Run web app" in the Run and Debug panel (F5); it starts on port 5001. Run "RoadScan: Run smoke test" the same way to execute the synthetic checks.

## Testing
Run `.\.venv\Scripts\python.exe smoke_test.py` for synthetic and invalid-input route checks. The supplied evidence/model_check.json is a standalone CPU inference check in the preparation environment, not a laptop or road-image test. Flask was unavailable there.

For parity, run notebook_parity.py as a Colab cell after the original create_model definition and Drive mount. Upload three distinct images; download reference.json. Place it and those same images in the local application folder. Run `.\.venv\Scripts\python.exe parity.py reference.json image1.jpg image2.jpg image3.jpg`. Compare counts, class IDs, scores rounded to 3 decimal places and boxes within one pixel; investigate discrepancies and avoid treating three empty predictions as meaningful evidence.

Upload three independently sourced, licensed road images outside RDD2022 using the browser; record source, actual detections, confidence, inference time, errors and observations. Capture upload and result screenshots. Test an invalid file. Record laptop CPU model and actual inference time. Do not fabricate results.

## GitHub and submission
GitHub regular files have a 100 MB limit; use Git LFS or a release asset for the checkpoint. Include instructions for obtaining the checkpoint before offline use. Do not commit the dataset or private files. Share the repository with the module team, verify access and add its URL to the deployment PDF. Use the PDF as a working draft and replace pending fields with actual evidence. Declare AI-assisted code and documentation support, and review, understand, test and adapt the implementation before submission.

Implementation uses the notebook architecture and PyTorch/torchvision APIs. The FrozenBatchNorm2d backbone reproduces the pretrained detector structure without downloading pretrained weights at runtime. The display threshold of 0.50 is provisional; scores are not calibrated probabilities. Educational inspection support only.
