# Training a better RoadScan model: step-by-step

This guide finishes the job started on 11 December 2026: training the RoadScan
detector for longer so it finds more damage in new photos. Then it puts the new
model in the app and in GitHub Codespaces.

Everything runs in **Google Colab** in a web browser, so any laptop works.
Sign in with **Bhavya's Google account** (bhavya29shah10@gmail.com) and use
**Bhavya's GitHub account** (bhavya29X).

---

## Why the model needs more training

The model in the app was trained for only **1 epoch** (one pass over the
training photos). On the 3,839 held-out test photos it scores:

| Measure (test set, 3,839 photos) | Current model |
|---|---|
| mAP@0.5 | **0.410** |
| mAP@0.5:0.95 | 0.170 |
| Recall (mAR@100) | 0.361 |
| AP Longitudinal Crack | 0.209 |
| AP Transverse Crack | 0.157 |
| AP Alligator Crack | 0.206 |
| AP Pothole | 0.108 |
| At the app's 0.50 cutoff | precision 0.453, recall 0.485 |

At the app's cutoff it misses about half of the labelled damage. The notebook
`training/finetune_colab.ipynb` continues training this model on the RDD2022
dataset (38,385 labelled road photos) with stronger augmentation. Then it compares
the old and new models on exactly the same test photos.

## What is already done

| Item | Where |
|---|---|
| Notebook | GitHub: `training/finetune_colab.ipynb` |
| Saved progress (epoch 1, step 1,000 of 7,677) | Bhavya's Drive: `My Drive/RoadScan_Finetune/progress.pth` |
| Current model's test scores | Drive: `RoadScan_Finetune/baseline_test.json` |
| List of the 3,839 test photos | Drive: `RoadScan_Finetune/test_split.csv` |

When you run the notebook again, it **continues from step 1,000**. It does not
start over.

---

## Part 1: Run the training in Colab

### 1. Open the notebook

1. On your laptop, open Chrome and sign in to Google as **Bhavya**.
2. Open this link:
   <https://colab.research.google.com/github/bhavya29X/Milestone-3/blob/main/training/finetune_colab.ipynb>
3. If the wrong Google account shows in the top right, click the avatar and
   switch to Bhavya.

### 2. Choose a GPU

1. Click **Runtime → Change runtime type**.
2. Pick **T4 GPU**. On Colab Pro, pick **L4** or **A100**, which is 2 to 4 times faster.
3. Click **Save**.

### 3. Check the settings (cell 1)

The first code cell has these settings. The defaults are fine:

```python
EPOCHS = 3        # extra epochs; about 2.6 hours each on a free T4
BATCH_SIZE = 4
BASE_LR = 0.01
```

- **3 epochs is about 8.5 hours on a T4**, which fits in one free Colab session
  (free sessions stop after about 12 hours).
- With Colab Pro (L4 or A100) you can set `EPOCHS = 5` to `8` for a better result.
- Keep `EPOCHS` the same between restarts of one training run. Changing it part
  way only shifts the learning-rate curve slightly, but it is cleaner not to.

### 4. Run it

1. Click **Runtime → Run all**.
2. When Colab asks **"Permit this notebook to access your Google Drive files?"**,
   click **Connect to Google Drive**, pick Bhavya's account, then **Continue / Allow**.
   Drive is where all progress and results are saved.
3. If Colab warns *"This notebook was not authored by Google"*, click **Run anyway**.
   The notebook is the one in Bhavya's own repository.

### 5. What happens and how long it takes (T4)

| Cell | What it does | Time |
|---|---|---|
| 1–3 | Settings, GPU check, Drive, fetches the current model from GitHub | 1–2 min |
| 4 | Downloads and unpacks RDD2022 (13 GB) | about 5 min |
| 5 | Builds the same 80/10/10 split as Milestone 2. It should print `Labelled images: 38385 \| train 30708 \| val 3838 \| test 3839` | under 1 min |
| 8 | Scores the current model. This is skipped because `baseline_test.json` is already in Drive | 0 min |
| 9 | **Training.** It prints `Resuming at epoch 1, step 1000`, shows a progress bar for each epoch, then scores the model on the 3,838 validation photos | about 2.6 h per epoch plus 15 min scoring |
| 10 | Compares the new and current models on the test photos and prints a table | about 30 min |
| 11 | Saves 12 test photos (3 of each damage type) to Drive | under 1 min |
| 12 | Splits the new model into 8 MB parts for GitHub | under 1 min |

During training the progress bar looks like this:

```
Epoch 1/3:  15%|██        | 1158/7677 [19:27<2:28:49, 1.22s/it, loss=0.235, lr=0.0100]
```

- `1.22s/it` is the speed. `[19:27<2:28:49]` means 19 minutes done and
  2 h 29 min left in this epoch.
- The loss should slowly go down. It started at about 0.23 to 0.24.

### 6. Keep it running

- **Keep the Colab tab open**, and keep the laptop awake and plugged in. Free Colab
  can disconnect if the tab sits idle for a long time or the laptop sleeps.
- Don't click **"Save in GitHub"** while it runs. You don't need it.
- Progress is saved to Drive **every 1,000 steps** and at the end of every epoch.

### 7. If it disconnects or stops

1. Open the notebook link again (step 1). Select the GPU again if Colab asks.
2. Click **Runtime → Run all**.
3. Cell 4 downloads the dataset again (about 5 minutes). Cell 9 prints
   `Resuming at epoch X, step Y` and carries on.

If Colab says **"You cannot currently connect to a GPU due to usage limits"**,
the free daily GPU allowance is used up. Wait a few hours (usually less than a
day) and try again. Nothing is lost.

### 8. Pausing on purpose

1. **Runtime → Interrupt execution** stops the cell.
2. **Runtime → Disconnect and delete runtime** frees the GPU so it doesn't use
   up the free allowance. Files in Drive are kept. The only things lost are the
   downloaded dataset and anything since the last 1,000-step save.

---

## Part 2: Read the result

Cell 10 prints a table like this:

```
Test set (3839 photos)              shipped       new
mAP@0.5                              0.4099    0.4xxx
mAP@0.5:0.95                         0.1704    0.1xxx
Recall (mAR@100)                     0.3615    0.3xxx
AP Longitudinal Crack                ...
...
cutoff 0.5: precision 0.453 -> 0.xxx | recall 0.485 -> 0.xxx
Cutoff with the best F1 on validation: 0.x
```

The same numbers are saved in Drive as `RoadScan_Finetune/comparison.json`.
Per-epoch validation scores are in `RoadScan_Finetune/history.json`.

**Only replace the app's model if the new model is better:**
its test `mAP@0.5` should be higher than **0.410**, and its recall at the
cutoff you will use should be higher than **0.485**. If it isn't better, keep
the current model and stop here.

### Optional: change the app's score cutoff

Cell 10 also suggests a cutoff (0.3, 0.4, 0.5 or 0.6). It picks the one with the
best balance of precision and recall on the **validation** photos, so the test
scores stay a fair check. To use it, change `"threshold": 0.5` in
`road_damage_app/config.json` (Part 3, step 5).

- A lower cutoff finds more damage but also shows more false alarms.
- The app's page shows the cutoff from `config.json` on its own, so no page
  changes are needed.

---

## Part 3: Put the new model on GitHub

After cell 12, Bhavya's Drive has:

```
My Drive/RoadScan_Finetune/
  ResNet50_finetuned.pth      (new model, about 160 MB)
  model_parts/                (20 parts of 8 MB each, plus SHA256)
  test_photos/                (12 photos plus labels.json)
  comparison.json, history.json, baseline_test.json, test_split.csv
```

GitHub's website accepts files up to 25 MB each, which is why the model is split
into 8 MB parts. The app joins them again with `assemble_model.py`.

### 1. Download the parts and photos from Drive

1. Open <https://drive.google.com> as Bhavya and go to `RoadScan_Finetune`.
2. Right-click `model_parts` → **Download**. Drive gives you a zip; unzip it.
3. Right-click `test_photos` → **Download**, then unzip it.

### 2. Replace the model parts on GitHub

1. Open <https://github.com/bhavya29X/Milestone-3/tree/main/road_damage_app/model_parts>
   signed in as **bhavya29X**.
2. Count the files. The repository has `ResNet50_best.pth.part00` to `.part19`
   plus `SHA256`. If the new download has a **different number of parts**, first
   delete the extra old ones: open each one, click **⋯ → Delete file**, then commit.
3. Click **Add file → Upload files**.
4. Drag in **all** the new `ResNet50_best.pth.partNN` files **and** the new
   `SHA256` file. They replace the old files with the same names.
5. Commit message: `New model: trained N more epochs`. Choose **Commit directly
   to the main branch** and click **Commit changes**.

> `SHA256` must come from the same run as the parts. `assemble_model.py`
> refuses to build the model if they don't match. This protects against a
> half-finished upload.

### 3. Add the 12 test photos

1. Go to <https://github.com/bhavya29X/Milestone-3/tree/main/road_damage_app>.
2. Click **Add file → Upload files**.
3. Make a folder by dragging the whole unzipped `test_photos` folder onto the
   page, or upload the files after typing `test_photos/` in the path.
4. Commit message: `Add 12 held-out test photos`. Click **Commit changes**.

`labels.json` lists, for each photo, the damage a person labelled in it. Use it to
check whether the app found the right things.

### 4. Optional: update the cutoff

Open `road_damage_app/config.json` on GitHub, click the pencil (edit), change
`"threshold": 0.5` to the suggested value, and commit.

### 5. Delete the local downloads

After uploading, delete the downloaded `model_parts` and `test_photos` folders
and zips from your laptop's Downloads folder. The copies on Drive and GitHub are
the real ones.

---

## Part 4: Update and test the app in GitHub Codespaces

1. Open <https://github.com/codespaces> as **bhavya29X**.
2. Open the existing **Milestone-3** codespace, or create one from the repo with
   **Code → Codespaces → Create codespace on main**. Free accounts can only run
   2 codespaces at once; stop one you don't need first.
3. In the codespace terminal, run:

   ```bash
   cd /workspaces/Milestone-3
   git pull
   cd road_damage_app
   python assemble_model.py
   pkill -f app.py; HOST=0.0.0.0 PORT=5000 python app.py
   ```

   `assemble_model.py` should print that it rebuilt `ResNet50_best.pth` and that
   the checksum matched.
4. A pop-up offers to open port 5000. Or open the **Ports** tab and click the
   globe icon next to **5000**.
5. In the app, click **Scan a photo**, choose one of the photos in
   `test_photos/`, and press the button. Compare what it finds with
   `test_photos/labels.json`. Try all 12.
6. Check that the time shown ("CPU inference") is still about 1–3 seconds per
   photo. The new model has the same size and design, so it should be the same
   speed as before.

A brand-new codespace sets itself up automatically (`.devcontainer`), which
includes running `assemble_model.py`, so it picks up the new model with no
extra steps.

### If something is wrong

To go back to the old model, open the commit history of
`road_damage_app/model_parts` on GitHub
(<https://github.com/bhavya29X/Milestone-3/commits/main/road_damage_app/model_parts>),
open the commit before yours and use **Revert**. Or upload the old parts again
from an earlier commit. Then repeat Part 4, step 3.

---

## Training on your own computer instead (optional)

This only makes sense with an **NVIDIA GPU with at least 8 GB of memory**. A
MacBook would take days. Colab is easier.

1. Install Python 3.12 and a CUDA build of PyTorch from <https://pytorch.org>.
2. `pip install torchmetrics pycocotools pandas scikit-learn tqdm jupyter`
3. Clone the repo, then run `python road_damage_app/assemble_model.py`.
4. Open `training/finetune_colab.ipynb` in Jupyter. In cell 1, change the paths
   in the `else:` branch so that `WORK`, `DATA_DIR` and `REPO` point at folders
   on your computer. In cell 2, replace the Drive lines with
   `OUT = Path("finetune_output")`.
5. Cell 4 uses `wget`. On Windows, download
   <https://ndownloader.figshare.com/files/38030910> in the browser instead,
   save it as `RDD2022.zip` in the `WORK` folder, and run the cell.
6. Run all cells. Results are written to `finetune_output/`.

## Files in this folder

| File | What it is |
|---|---|
| `finetune_colab.ipynb` | The notebook to run in Colab |
| `build_notebook.py` | The notebook's source. `python build_notebook.py` rebuilds the `.ipynb`; `--run` with `ROADSCAN_LOCAL_TEST` set runs a tiny CPU test |
| `README.md` | This guide |
