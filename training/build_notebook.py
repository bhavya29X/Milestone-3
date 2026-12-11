"""Builds finetune_colab.ipynb from the cells below.

The notebook keeps training the RoadScan Faster R-CNN from the checkpoint the
app ships with, on the same RDD2022 split the Milestone 2 notebook used
(seed 42, 80/10/10 stratified by country), and measures the old and new
models on the same held-out test photos.

Run locally with ROADSCAN_LOCAL_TEST=/path/to/tiny_dataset to smoke-test
the code on CPU: python build_notebook.py --run
"""
import json
import sys
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md("""
# RoadScan: keep training the detector

The model in the app was trained for **one epoch** (validation mAP@0.5 = 0.41).
This notebook continues training it for more epochs with stronger augmentation,
then compares the old and new models on the same held-out test photos.

**Before you start:** Runtime → Change runtime type → **GPU** (T4 is fine; L4 or A100 is faster).
Then Runtime → Run all. Progress is saved to Google Drive after every 1,000 steps,
so if Colab disconnects, reconnect and **Run all** again: it carries on where it stopped.
""")

code(r'''
# 1. Settings
import os, sys, json, time, math, random, shutil, zipfile, subprocess, gc
from pathlib import Path

LOCAL_TEST = os.environ.get("ROADSCAN_LOCAL_TEST")  # only set when testing on a laptop

EPOCHS = 3               # extra epochs on top of the shipped model (~2.6 h each on a T4)
BATCH_SIZE = 4
BASE_LR = 0.01           # for batch 4; warmup then cosine decay
WARMUP_STEPS = 500
SAVE_EVERY = 1000        # steps between progress saves
TRAIN_SIZES = (512, 576, 640, 704, 768, 832, 896)  # multi-scale training
SEED = 42

if LOCAL_TEST:
    EPOCHS, BATCH_SIZE, WARMUP_STEPS, SAVE_EVERY = 2, 2, 2, 2
    WORK = Path(LOCAL_TEST)
    OUT = WORK / "out"
    DATA_DIR = WORK / "RDD2022"
    REPO = Path(os.environ["ROADSCAN_REPO"])
else:
    WORK = Path("/content")
    DATA_DIR = WORK / "RDD2022"
    REPO = WORK / "Milestone-3"
OUT.mkdir(parents=True, exist_ok=True) if LOCAL_TEST else None
print("Local test" if LOCAL_TEST else "Colab run")
''')

code(r'''
# 2. GPU, packages and Google Drive (progress is kept in Drive)
if not LOCAL_TEST:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchmetrics", "pycocotools"], check=True)
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/RoadScan_Finetune")
    OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import xml.etree.ElementTree as ET
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from torchvision.models import resnet50
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.ops import box_iou

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
print("torch", torch.__version__)
print("Saving progress to:", OUT)
if not LOCAL_TEST and DEVICE.type != "cuda":
    raise SystemExit("No GPU. Runtime -> Change runtime type -> GPU, then Run all again.")
''')

code(r'''
# 3. The app's current model, rebuilt from the GitHub repo
if not LOCAL_TEST and not (REPO / "road_damage_app" / "ResNet50_best.pth").exists():
    if not REPO.exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/bhavya29X/Milestone-3.git", str(REPO)], check=True)
    subprocess.run([sys.executable, "assemble_model.py"], cwd=REPO / "road_damage_app", check=True)
APP = REPO / "road_damage_app"
CONFIG = json.loads((APP / "config.json").read_text())
BASE_CKPT = APP / "ResNet50_best.pth"
print(CONFIG["architecture"], "| shipped checkpoint:", BASE_CKPT.stat().st_size // 2**20, "MB")
''')

code(r'''
# 4. Download and unpack RDD2022 (13 GB, about 15-25 minutes)
URL = "https://ndownloader.figshare.com/files/38030910"
ZIP = WORK / "RDD2022.zip"
if not LOCAL_TEST:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not (DATA_DIR / ".all_done").exists():
        if not ZIP.exists() or ZIP.stat().st_size < 13_000_000_000:
            subprocess.run(["wget", "-q", "--show-progress", "-c", "-O", str(ZIP), URL], check=True)
        with zipfile.ZipFile(ZIP) as outer:
            for name in [n for n in outer.namelist() if n.lower().endswith(".zip")]:
                dest = DATA_DIR / Path(name).stem
                if (dest / ".extraction_complete").exists():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                tmp = WORK / "country.zip"
                with outer.open(name) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 8 << 20)
                with zipfile.ZipFile(tmp) as inner:
                    inner.extractall(dest)
                tmp.unlink()
                (dest / ".extraction_complete").touch()
                print("Unpacked", dest.name)
        ZIP.unlink(missing_ok=True)
        (DATA_DIR / ".all_done").touch()
print("Countries:", sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir()))
''')

code(r'''
# 5. Same index and the same 80/10/10 split as the Milestone 2 notebook
from sklearn.model_selection import train_test_split

CLASSES = {"D00": 1, "D10": 2, "D20": 3, "D40": 4}
NAMES = {1: "Longitudinal Crack", 2: "Transverse Crack", 3: "Alligator Crack", 4: "Pothole"}


def parse_annotation(xml_path):
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in CLASSES:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            box = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        except (ValueError, TypeError):
            continue
        boxes.append(box)
        labels.append(CLASSES[name])
    return boxes, labels


records = []
for country_dir in sorted(DATA_DIR.iterdir()):
    if not country_dir.is_dir():
        continue
    images = sorted(p for p in country_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    xml_lookup = {p.stem: p for p in country_dir.rglob("*.xml")}
    for image_path in images:
        xml_path = xml_lookup.get(image_path.stem)
        if xml_path is None:
            continue
        records.append({"country": country_dir.name, "image_path": str(image_path), "xml_path": str(xml_path)})

df = pd.DataFrame(records).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
train_df, temp_df = train_test_split(df, test_size=0.20, random_state=SEED, stratify=df["country"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["country"])
train_df, val_df, test_df = (d.reset_index(drop=True) for d in (train_df, val_df, test_df))
print(f"Labelled images: {len(df)} | train {len(train_df)} | val {len(val_df)} | test {len(test_df)}")
if not LOCAL_TEST and len(df) != 38385:
    print("WARNING: the Milestone 2 notebook found 38385 labelled images; this split may differ.")
test_df.to_csv(OUT / "test_split.csv", index=False)
''')

code(r'''
# 6. Dataset with stronger augmentation for training
class RDD(Dataset):
    def __init__(self, frame, augment=False):
        self.frame, self.augment = frame.reset_index(drop=True), augment

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        image = Image.open(row.image_path).convert("RGB")
        w, h = image.size
        raw_boxes, raw_labels = parse_annotation(row.xml_path)
        boxes, labels = [], []
        for (x1, y1, x2, y2), lab in zip(raw_boxes, raw_labels):
            x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
            y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(lab)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        if self.augment:
            image = TF.adjust_brightness(image, random.uniform(0.7, 1.3))
            image = TF.adjust_contrast(image, random.uniform(0.7, 1.3))
            image = TF.adjust_saturation(image, random.uniform(0.7, 1.3))
            if random.random() < 0.3:
                image = TF.gaussian_blur(image, kernel_size=3)
        image = TF.to_tensor(image)
        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
            if len(boxes):
                x1 = boxes[:, 0].clone()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - x1
        return image, {"boxes": boxes, "labels": labels}


def collate(batch):
    return tuple(zip(*batch))


def loader(frame, augment=False, batch=1, indices=None):
    ds = RDD(frame, augment)
    if indices is not None:
        ds = torch.utils.data.Subset(ds, indices)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0 if LOCAL_TEST else 2,
                      collate_fn=collate, pin_memory=DEVICE.type == "cuda")
''')

code(r'''
# 7. Model built exactly as the app's inference.py builds it
def build_model():
    c = CONFIG
    model = FasterRCNN(_resnet_fpn_extractor(resnet50(weights=None, norm_layer=FrozenBatchNorm2d), 3),
                       num_classes=c["num_classes"], min_size=c["min_size"], max_size=c["max_size"],
                       image_mean=c["image_mean"], image_std=c["image_std"])
    for layer in model.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0  # inference.py sets this; keep training and the app identical
    return model


def load_state(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck["model"], strict=True)
    return model


def eval_mode(model):
    model.eval()
    model.transform.min_size = (CONFIG["min_size"],)
    return model
''')

code(r'''
# 8. Measurement: mAP plus precision and recall at each score cutoff
from torchmetrics.detection.mean_ap import MeanAveragePrecision

CUTOFFS = [0.3, 0.4, 0.5, 0.6]


@torch.no_grad()
def measure(model, frame, label, limit=None):
    eval_mode(model).to(DEVICE)
    idx = list(range(len(frame)))[:limit] if limit else None
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    hits = {t: {"tp": 0, "fp": 0} for t in CUTOFFS}
    n_true = 0
    for images, targets in tqdm(loader(frame, indices=idx), desc=label, leave=False):
        preds = model([i.to(DEVICE) for i in images])
        preds = [{k: v.cpu() for k, v in p.items()} for p in preds]
        refs = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds, refs)
        for p, t in zip(preds, refs):
            n_true += len(t["labels"])
            for cut in CUTOFFS:
                keep = p["scores"] >= cut
                pb, pl = p["boxes"][keep], p["labels"][keep]
                used = set()
                if len(pb) and len(t["boxes"]):
                    iou = box_iou(pb, t["boxes"])
                    for i in range(len(pb)):
                        best, best_j = 0.0, -1
                        for j in range(len(t["boxes"])):
                            if j in used or pl[i] != t["labels"][j]:
                                continue
                            if iou[i, j] > best:
                                best, best_j = float(iou[i, j]), j
                        if best >= 0.5:
                            used.add(best_j)
                            hits[cut]["tp"] += 1
                        else:
                            hits[cut]["fp"] += 1
                else:
                    hits[cut]["fp"] += len(pb)
    r = metric.compute()
    out = {"images": len(idx) if idx else len(frame), "mAP50": float(r["map_50"]), "mAP50_95": float(r["map"]),
           "mAR100": float(r["mar_100"])}
    for cls, v in zip(torch.atleast_1d(r["classes"]).tolist(), torch.atleast_1d(r["map_per_class"]).tolist()):
        out[f"AP_{NAMES[cls]}"] = float(v)
    for cut in CUTOFFS:
        tp, fp = hits[cut]["tp"], hits[cut]["fp"]
        prec, rec = tp / max(tp + fp, 1), tp / max(n_true, 1)
        out[f"cut_{cut}"] = {"precision": round(prec, 4), "recall": round(rec, 4),
                             "F1": round(2 * prec * rec / max(prec + rec, 1e-9), 4)}
    return out


baseline_file = OUT / "baseline_test.json"
if baseline_file.exists():
    baseline = json.loads(baseline_file.read_text())
else:
    baseline = measure(load_state(build_model(), BASE_CKPT), test_df, "Shipped model on test")
    baseline_file.write_text(json.dumps(baseline, indent=2))
print(json.dumps(baseline, indent=2))
''')

code(r'''
# 9. Keep training (resumes automatically from Drive after a disconnect)
STATE = OUT / "progress.pth"
BEST = OUT / "ResNet50_finetuned.pth"
LOG = OUT / "history.json"

model = load_state(build_model(), BASE_CKPT).to(DEVICE)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=BASE_LR, momentum=0.9, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
steps_per_epoch = math.ceil(len(train_df) / BATCH_SIZE)
total_steps = EPOCHS * steps_per_epoch


def lr_at(step):
    if step < WARMUP_STEPS:
        return BASE_LR * (0.1 + 0.9 * step / WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    return BASE_LR * 0.5 * (1 + math.cos(math.pi * progress))


start_epoch, start_batch, best_map = 0, 0, -1.0
history = json.loads(LOG.read_text()) if LOG.exists() else []
if STATE.exists():
    s = torch.load(STATE, map_location="cpu", weights_only=False)
    model.load_state_dict(s["model"])
    optimizer.load_state_dict(s["optimizer"])
    scaler.load_state_dict(s["scaler"])
    start_epoch, start_batch, best_map = s["epoch"], s["batch"], s["best_map"]
    print(f"Resuming at epoch {start_epoch + 1}, step {start_batch}")


def save_progress(epoch, batch):
    tmp = STATE.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "batch": batch, "best_map": best_map}, tmp)
    tmp.replace(STATE)


for epoch in range(start_epoch, EPOCHS):
    order = torch.randperm(len(train_df), generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
    first = start_batch if epoch == start_epoch else 0
    todo = order[first * BATCH_SIZE:]
    model.train()
    model.transform.min_size = TRAIN_SIZES
    running, t0, k = 0.0, time.time(), -1
    bar = tqdm(loader(train_df, augment=True, batch=BATCH_SIZE, indices=todo),
               total=math.ceil(len(todo) / BATCH_SIZE), desc=f"Epoch {epoch + 1}/{EPOCHS}")
    for k, (images, targets) in enumerate(bar):
        b = first + k
        step = epoch * steps_per_epoch + b
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step)
        images = [i.to(DEVICE, non_blocking=True) for i in images]
        targets = [{kk: v.to(DEVICE) for kk, v in t.items()} for t in targets]
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        scaler.step(optimizer)
        scaler.update()
        running += loss.item()
        bar.set_postfix(loss=f"{running / (k + 1):.3f}", lr=f"{lr_at(step):.4f}")
        if (b + 1) % SAVE_EVERY == 0:
            save_progress(epoch, b + 1)
    val = measure(model, val_df, f"Validation after epoch {epoch + 1}")
    entry = {"epoch": epoch + 1, "loss": running / max(k + 1, 1), "minutes": round((time.time() - t0) / 60, 1), **val}
    history.append(entry)
    LOG.write_text(json.dumps(history, indent=2))
    print(f"Epoch {epoch + 1}: loss {entry['loss']:.3f} | val mAP50 {val['mAP50']:.4f} | "
          f"mAP50:95 {val['mAP50_95']:.4f} | recall {val['mAR100']:.4f}")
    if val["mAP50"] > best_map:
        best_map = val["mAP50"]
        torch.save({"architecture": "Faster R-CNN ResNet50-FPN", "state_dict": model.state_dict(),
                    "epoch": 1 + epoch + 1}, BEST)
        print("  saved as the best model so far")
    save_progress(epoch + 1, 0)
print("Training finished. Best validation mAP50:", round(best_map, 4))
''')

code(r'''
# 10. Old vs new on the same held-out test photos, and a cutoff chosen on validation
new = load_state(build_model(), BEST)
val_best = measure(new, val_df, "New model on validation")
cutoff = max(CUTOFFS, key=lambda c: val_best[f"cut_{c}"]["F1"])
result = measure(new, test_df, "New model on test")
summary = {"chosen_cutoff_from_validation": cutoff, "shipped_model_test": baseline, "new_model_test": result,
           "new_model_validation": val_best}
(OUT / "comparison.json").write_text(json.dumps(summary, indent=2))

rows = [("mAP@0.5", "mAP50"), ("mAP@0.5:0.95", "mAP50_95"), ("Recall (mAR@100)", "mAR100")]
rows += [(f"AP {n}", f"AP_{n}") for n in NAMES.values()]
print(f"{'Test set (' + str(result['images']) + ' photos)':34} {'shipped':>9} {'new':>9}")
for title, key in rows:
    print(f"{title:34} {baseline.get(key, 0):9.4f} {result.get(key, 0):9.4f}")
for c in CUTOFFS:
    o, n = baseline[f"cut_{c}"], result[f"cut_{c}"]
    print(f"cutoff {c}: precision {o['precision']:.3f} -> {n['precision']:.3f} | recall {o['recall']:.3f} -> {n['recall']:.3f}")
print("Cutoff with the best F1 on validation:", cutoff)
print("New model file:", BEST)
''')

code(r'''
# 11. Twelve held-out test photos (never used in training) to try in the app
PHOTOS = OUT / "test_photos"
PHOTOS.mkdir(exist_ok=True)
rng = random.Random(SEED)
picked, notes = [], {}
pool = list(range(len(test_df)))
rng.shuffle(pool)
want = {1: 3, 2: 3, 3: 3, 4: 3}  # three photos showing each damage type
for i in pool:
    row = test_df.iloc[i]
    _, labels = parse_annotation(row.xml_path)
    kinds = sorted(set(labels))
    for k in kinds:
        if want.get(k, 0) > 0:
            want[k] -= 1
            picked.append(i)
            break
    if sum(want.values()) == 0:
        break
for n, i in enumerate(picked, 1):
    row = test_df.iloc[i]
    boxes, labels = parse_annotation(row.xml_path)
    name = f"test_{n:02d}_{row.country}{Path(row.image_path).suffix.lower()}"
    shutil.copy(row.image_path, PHOTOS / name)
    notes[name] = {"country": row.country, "source": Path(row.image_path).name,
                   "labelled_damage": [{"type": NAMES[l], "box": [round(v) for v in b]} for b, l in zip(boxes, labels)]}
(PHOTOS / "labels.json").write_text(json.dumps(notes, indent=2))
print(len(picked), "photos saved to", PHOTOS)
''')

code(r'''
# 12. Split the new model into parts under 25 MB, the GitHub web-upload limit
import hashlib
PARTS = OUT / "model_parts"
shutil.rmtree(PARTS, ignore_errors=True)
PARTS.mkdir()
data = BEST.read_bytes()
size = 8 * 2**20  # same part size as the repo's model_parts
for n in range(math.ceil(len(data) / size)):
    (PARTS / f"ResNet50_best.pth.part{n:02d}").write_bytes(data[n * size:(n + 1) * size])
(PARTS / "SHA256").write_text(hashlib.sha256(data).hexdigest() + "  ResNet50_best.pth\n")
print(len(list(PARTS.glob("*.part*"))), "parts in", PARTS)
''')


def build(path):
    nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, text in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    Path(path).write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    build(here / "finetune_colab.ipynb")
    print("wrote", here / "finetune_colab.ipynb")
    if "--run" in sys.argv:
        g = {"__name__": "__main__"}
        for kind, text in CELLS:
            if kind == "code":
                exec(compile(text, "cell", "exec"), g)
