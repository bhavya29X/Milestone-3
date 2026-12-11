# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Students and course reviewers assessing a university milestone prototype (confirmed by the user). They upload a road photograph on a laptop, read what the model detected, and judge whether the pipeline works and is understood.

## Product Purpose

RoadScan is an AI-assisted inspection prototype. It detects four road damage classes (longitudinal crack, transverse crack, alligator crack, pothole) in an uploaded JPG or PNG with a Faster R-CNN ResNet50-FPN model. Success means a reader can upload an image and understand each detection, its confidence and the model's limits in about a minute (inferred from the README's testing and submission goals).

## Positioning

A local prototype. Inference runs on the user's own machine on CPU with the supplied checkpoint, with no account and no upload to a server (inferred from the code and README).

## Operating Context

Runs at http://127.0.0.1 through Flask, started from a terminal or Visual Studio Code, on macOS or Windows laptops. Results are read as provisional: predictions need human confirmation.

## Capabilities and Constraints

- Upload: JPG or PNG only, at most 8 MB and 20 megapixels (enforced by the server).
- Routes that must not change: `GET /` (form), `POST /` (form submission, returns results), `POST /api/predict` (JSON).
- Form field name `image` must stay as it is.
- Results show: detection count, CPU inference time in seconds, the threshold (50%), the original and annotated images, a table of damage type and confidence, and a download of the annotated PNG.
- Class names: Longitudinal Crack, Transverse Crack, Alligator Crack, Pothole.
- Existing messages must stay identical: "Invalid image. Upload a valid JPG or PNG.", "Maximum upload size is 8 MB.", "Model unavailable. See terminal for details.", "No detections above threshold; damage may still be present.", and the disclaimer.
- Undecided: the final display threshold. 0.50 is provisional, and scores are not calibrated probabilities.

## Brand Commitments

Name: RoadScan. Voice: plain and careful. The disclaimer must stay: "Educational inspection prototype. Predictions may miss damage or produce false alarms; confirm findings through human inspection."

## Evidence on Hand

- Trained checkpoint `ResNet50_best.pth`, and the notebook `milestone2.ipynb`.
- Synthetic checks only (`smoke_test.py`, `evidence/model_check.json`). No real road photographs have been run through the model yet.
- Absent, and must not be fabricated: real detection examples, accuracy figures, parity results, and sample road photos.

## Product Principles

1. Show the model's limits beside its output. Never imply the detections are certified.
2. Keep one upload-and-read path: choose a file, press one button, read the result.
3. Show every detection and its confidence, not only the top one, so the reader can check the model.
4. Local and private by default: nothing leaves the machine.

## Accessibility & Inclusion

Proposed, not confirmed: the form works from the keyboard with visible focus, both images have alt text, and motion respects the reduced-motion setting.
