# Task 2 Report: Spotting Defective Metal Nuts (Beginner-Friendly Guide)

## What Is This Task About? (Zero Prior Knowledge Needed)
In a factory, cameras take photos of metal parts coming off a machine. Our job is to build an AI inspector that looks at a photo of a **metal nut** and decides whether it is **good** (safe to ship) or **defective** (damaged and must be pulled aside).

---

## Step-by-Step Workflow

```mermaid
flowchart LR
    A["1. Download Data<br/>(335 metal_nut photos)"] --> B["2. Clean Split<br/>(60% train / 20% val / 20% test)"]
    B --> C["3. Train AI (2 Stages)<br/>(Pretrained EfficientNetB0)"]
    C --> D["4. Pick Cutoff on Val<br/>(Threshold = 0.49 via F2)"]
    D --> E["5. Final Exam on Test<br/>(100% caught, 0 missed)"]
    E --> F["6. Save Brain for Task 3<br/>(efficientnet_b0_metal_nut.h5)"]
```

---

## 1. Exploring the Dataset (`prepare_data.py`)
We picked the **`metal_nut`** category from the public **MVTec AD** dataset (`335` color photos, `700 × 700` pixels each).
- **Good parts:** `242` photos (`72.2%`)
- **Defective parts:** `93` photos (`27.8%`), split across **4 kinds of damage**:
  - `bent` (`25`): a corner or wing of the nut is bent/dented.
  - `color` (`22`): unwanted paint spot or discoloration on the metal.
  - `flip` (`23`): the nut was placed upside-down.
  - `scratch` (`23`): scrape marks on the metal surface.

See [data_exploration.png](data_exploration.png) for sample photos of each type and the exact counts.

---

## 2. How We Split the Data Fairly (No Cheating / No Leakage)
Think of splitting data like studying for an exam:
- **Train set (`201` photos, 60%):** The practice questions the AI studies from.
- **Validation set (`67` photos, 20%):** A mock quiz used to tune settings (like our cutoff score).
- **Test set (`67` photos, 20%):** The locked final exam the AI never sees until the very end.

**Why we couldn't use MVTec's original folders:** MVTec puts *only* `good` images in its `train/` folder (`220` good, `0` defective). A yes/no classifier cannot learn what a defect looks like if it has never seen one! So we combined all `335` photos first, then split them `60% / 20% / 20%` while keeping the same mix of `good`, `bent`, `color`, `flip`, and `scratch` in every group (saved in [splits.csv](splits.csv)). Code assertions guarantee no photo ever appears in two groups.

---

## 3. How the AI Model Was Trained (`train_eval.py`)
Instead of teaching a model from zero on only `201` training photos (which would make it memorize photos instead of learning general shapes), we used **transfer learning**:
- **Starting brain (`EfficientNetB0`):** A model already trained on millions of everyday photos, so it already understands edges, textures, and shapes.
- **Smart image edits during training (Augmentation):** We randomly flipped and rotated training photos (a nut rotated in a photo is still valid), and made tiny brightness/contrast tweaks. We avoided heavy color changes (because `color` is a real defect!) and avoided cropping (so we don't chop off a `bent` edge).
- **Handling imbalance:** Since good photos outnumber defects `2.6 to 1`, we gave defective photos `2.59×` importance during training so the model doesn't ignore them.
- **2-Stage Training:**
  1. *Stage 1 (8 epochs):* Freeze the pretrained brain and train only the new yes/no output layer.
  2. *Stage 2 (up to 20 epochs):* Unfreeze the top 40 layers with a tiny learning rate so it adapts gently to metal nuts, saving the version with the lowest validation error (`val_loss = 0.1031` at Epoch 19).

---

## 4. Results on the Final Exam (Test Set = `67` Photos)

First, here is what the scorecard terms mean in plain English:
- **Confusion Matrix:** A 4-box scorecard:
  - **TN (True Negative):** Good nut, correctly called `good`.
  - **FP (False Positive / False Alarm):** Good nut, wrongly flagged `defective`.
  - **FN (False Negative / Missed Defect):** Defective nut, wrongly called `good` (**the most dangerous mistake!**).
  - **TP (True Positive):** Defective nut, correctly caught as `defective`.
- **Precision:** Out of everything the AI flagged as defective, how many were actually defective?
- **Recall:** Out of all truly defective nuts, how many did the AI catch?

| Cutoff Used | Precision | Recall | Accuracy | Scorecard (`TN / FP / FN / TP`) |
|---|---:|---:|---:|---|
| Default (`0.50`) | `1.000` (100%) | `1.000` (100%) | `1.000` (100%) | `49 / 0 / 0 / 18` |
| **Chosen (`0.49`)** | **`1.000` (100%)** | **`1.000` (100%)** | **`1.000` (100%)** | **`49 / 0 / 0 / 18`** |

Every defect type on the test set was caught (`5/5` bent, `5/5` color, `4/4` flip, `4/4` scratch, and `49/49` good). See [training_history.png](training_history.png) and [evaluation_plots.png](evaluation_plots.png).

---

## 5. Why We Picked Cutoff `0.49` (The Safety Trade-Off)
The model outputs a score from `0.00` (definitely good) to `1.00` (definitely defective). We pick the cutoff rule (`score >= cutoff → defective`) using the **validation set** (`67` photos):
- On a factory line, **missing a broken nut (`FN`) is far worse than a false alarm (`FP`)**—a bad nut can break a customer's machine, while a false alarm just means a worker glances at one good nut for 2 seconds.
- On our validation quiz, raising the cutoff to `~0.73` gave `0` false alarms (`100%` precision) **but let `1` defective nut slip through** (`94.7%` recall).
- By optimizing **$F_2$-score** (a metric that values catching defects `2×` more than avoiding false alarms), we chose **`0.49`**: it caught **`100%` (`19/19`) of validation defects** at the small cost of `2` false alarms (`TN=46, FP=2, FN=0, TP=19`).

---

## 6. Known Weaknesses (Honest Limitations)
1. **Small dataset (`335` total; `18` test defects):** Getting `100%` on `67` test images is great, but with small numbers, even 2 harder images could lower the score (just as `2` good nuts triggered false alarms on validation).
2. **Only knows the 4 defect types it saw:** Because it trained on `bent`, `color`, `flip`, and `scratch`, a completely new kind of defect (like rust or a crack) could fool it—which is why **Task 4** builds a second detector using only good images.
3. **Shrinking images (`700×700 → 224×224`):** Shrinking photos to fit `EfficientNetB0` blurs fine details, making tiny hairline scratches harder to see.
4. **Saved for Task 3:** Trained model saved in [efficientnet_b0_metal_nut.h5](efficientnet_b0_metal_nut.h5) and cutoff/metrics in [metrics.json](metrics.json).
