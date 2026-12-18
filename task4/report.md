Task 4 Report: Finding Defects Using Only Good Photos

Goal
In real factories, defects are rare. When a new production line starts, you may have plenty of photos of good parts and zero photos of broken ones. In Task 4, we build an anomaly detector that learns only what good metal nuts look like, flags anything unusual, and compares fairly against Task 2 on the exact same test set.

Workflow Diagram

![Task 4 Workflow](workflow.png)

Basic Ideas for Complete Beginners

1. What is anomaly detection?
   Instead of studying examples of broken parts, the computer only studies normal parts. Anything that looks noticeably different from all normal examples is flagged as an anomaly (likely a defect).

2. What is a patch lookup bank (k-Nearest Neighbors)?
   Instead of summarizing an entire photo into one number (which can hide a tiny scratch), we divide every photo into a 7 by 7 grid of 49 small patches. We save all normal patches from good training photos into a big reference library. When a new photo arrives, each of its 49 patches is compared to its closest match in the normal library. If even one patch looks very different from normal, the nut is flagged as defective.

3. What does AUROC mean?
   AUROC measures how cleanly the model separates good parts from defective parts across all possible cutoffs. A score of 0.500 means random guessing, and 1.000 means perfect separation.

How Our System Works Step by Step (anomaly_detection.py)

1. Load the exact same splits as Task 2 (splits.csv), but take only the 145 good training photos (zero defective photos).
2. Pass them through a frozen pretrained EfficientNetB0 (no fine-tuning at all) to get 49 patch patterns per photo, storing 7,105 normal patches in total.
3. Score the 48 good validation photos and set the alarm cutoff at the 95th percentile (0.6306), meaning we still use zero defective labels even to set the cutoff.
4. Score the exact same 67-image test set from Task 2 (49 good, 18 defective) using the largest patch mismatch per photo, and draw heatmaps showing which regions look abnormal.

Why We Chose This Method Instead of Alternatives

1. Dividing each photo into 49 spatial patches instead of 1 global image vector:
   Averaging the whole image into one vector dilutes small local flaws like a thin scratch or edge dent. Checking 49 patches individually catches tiny local defects and produces visual heatmaps.

2. Setting the cutoff using only good validation photos (95th percentile) instead of tuning on defective photos:
   Keeps Task 4 realistic for Day 1 deployment in a factory where no defective photos exist yet.

3. Comparing Task 4 (Good-Only) against Task 2 (Supervised):
   Task 2 needs labeled defects to train, while Task 4 needs only normal photos and can catch brand-new, unseen defect types.

Comparison Results (Same 67 Test Photos: 49 Good, 18 Defective)

Task 2 (Fine-tuned EfficientNetB0, trained on 145 good + 56 defective):
Precision: 100 percent (1.000)
Recall: 100 percent (1.000)
AUROC: 1.000
Scorecard: TN 49, FP 0, FN 0, TP 18

Task 4 (Frozen EfficientNetB0 + Patch kNN, trained on 145 good only):
Precision: 81.8 percent (0.818)
Recall: 100 percent (1.000)
AUROC: 0.989
Scorecard: TN 45, FP 4, FN 0, TP 18

Anomaly Heatmaps on Defective Nuts

The bright red spots highlight the patches that differed most from normal training photos, pinpointing the bent wing, the dark paint mark, and the upside-down surface.

![Anomaly Heatmaps on Defective Nuts](anomaly_heatmaps.png)

Trade-offs and Which One to Deploy

1. Precision vs. data required:
   Task 2 achieved 100 percent precision (0 false alarms) because it learned exact differences from labeled defect examples. Task 4 produced 4 false alarms on good test parts because it never saw any defective examples.

2. Catching all defects and surprise flaws:
   Task 4 still caught 100 percent of all test defects (18 out of 18, 0 missed) without ever seeing a defective training photo, and unlike Task 2, it can detect completely unexpected new defect types while showing operators where the flaw is.

3. Deployment plan:
   Deploy Task 4 on Day 1 of a new production line when only good photos exist. Once enough labeled defect photos are collected over time, switch to Task 2 (with cutoff 0.49) for zero false alarms, or run both together so Task 4 acts as a safety net for surprise defects.
