# Task 4 Report: Finding Defects Using Only Good Photos (Beginner-Friendly Guide)

## What Is This Task About? (Zero Prior Knowledge Needed)
In real factories, broken parts are rare—when a new machine starts up, you might have hundreds of photos of **good** parts and **zero** photos of defective ones.
So in Task 4, we built a **second inspector** that **never sees a single defective photo during training**. Instead, it memorizes what normal parts look like and raises a flag whenever a new photo looks *unusual* (**anomaly detection**).

---

## Step-by-Step Workflow

```mermaid
flowchart LR
    A["1. Take Good Photos Only<br/>(145 train + 48 val good)"] --> B["2. Frozen EfficientNetB0<br/>(Split each photo into 7x7 patches)"]
    B --> C["3. Build Normal Memory Bank<br/>(7,105 normal patch patterns)"]
    C --> D["4. Set Cutoff on Good Val<br/>(95th percentile = 0.6306)"]
    D --> E["5. Score Same Test Set<br/>(Compare each patch to closest good)"]
    E --> F["6. Result & Heatmaps<br/>(100% recall, 0.989 AUROC)"]
```

---

## How It Works in Plain English (`anomaly_detection.py`)
1. **Use the exact same test set as Task 2 (`67` photos):** That way, comparing Task 2 and Task 4 is 100% fair.
2. **No fine-tuning, no defect labels:** We take only the `145` good training photos and pass them through a frozen `EfficientNetB0` (pretrained on everyday objects).
3. **Break each photo into a $7 \times 7$ grid (`49` small patches):** Instead of shrinking a whole photo into one average number (which could miss a tiny scratch), we save all $145 \times 49 = 7,105$ normal patch patterns in a lookup bank (**k-Nearest Neighbors / kNN**).
4. **Score a new photo:** For each of the `49` patches in a test photo, we measure how far it is from its closest matching normal patch. The **biggest patch mismatch** becomes the photo's anomaly score—and plotting those `49` mismatch numbers gives a red-to-blue **heatmap** showing *where* the defect is!
5. **Set the cutoff without touching defects:** Using `48` good validation photos, we set the cutoff at the `95th` percentile (`0.6306`), meaning roughly `95%` of normal parts stay safely below the alarm line.

---

## Comparison Table (Same Test Set: `49` Good, `18` Defective)

*Quick reminder: **Precision** = how often a defect alarm is real; **Recall** = how many real defects we caught; **AUROC** = overall separation score (`1.000` is perfect, `0.500` is random guessing).*

| Method | What It Trained On | Precision | Recall | AUROC | Scorecard (`TN / FP / FN / TP`) |
|---|---|---:|---:|---:|---|
| **Task 2: Fine-tuned `EfficientNetB0`** | `145` good + `56` defective | `1.000` (100%) | `1.000` (100%) | `1.000` | `49 / 0 / 0 / 18` |
| **Task 4: Frozen `EfficientNetB0` + Patch kNN** | `145` good **only** (`0` defects) | `0.818` (81.8%) | `1.000` (100%) | `0.989` | `45 / 4 / 0 / 18` |

See [anomaly_heatmaps.png](anomaly_heatmaps.png) to see the red hotspots landing directly on the `bent`, `color`, and `flip` defects.

---

## Trade-offs & Which One We Would Deploy
- **Task 2 wins on precision (`100%` vs `81.8%`):** Because Task 2 trained on labeled defects, it triggered `0` false alarms on the test set, whereas Task 4 flagged `4` good nuts as false alarms (`FP = 4`).
- **Task 4 wins on Day 1 and on surprise defects:** Task 4 caught **every single defect (`18/18`, `100%` recall)** without seeing a single defective training photo, *and* it can catch brand-new defect types (like rust or cracks) that Task 2 has never seen—plus it highlights *where* the problem is.
- **Which to deploy?**
  - **Start with Task 4** on a new factory line when you only have good photos.
  - **Switch to (or combine with) Task 2** once you collect enough labeled defect photos so you keep `100%` recall while cutting down false alarms.
