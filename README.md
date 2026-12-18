# TASKS_IQUBE

Solutions for the 4 iQube Starter Kit tasks:

- **[task1/](task1/)** — 2-layer neural network trained on MNIST from scratch using only NumPy (`92.80%` test accuracy), with numerical gradient checking, training curves, and notes ([notes.md](task1/notes.md)).
- **[task2/](task2/)** — MVTec AD `metal_nut` defect classifier (`EfficientNetB0` fine-tuned with leak-free 60/20/20 splits and $F_2$-based threshold `0.49`, `100%` test recall & precision), report ([report.md](task2/report.md)), and saved model (`efficientnet_b0_metal_nut.h5`).
- **[task3/](task3/)** — FastAPI prediction service (`GET /health`, `POST /predict`) + Streamlit demo app, pinned `requirements.txt`, and setup instructions ([README.md](task3/README.md)).
- **[task4/](task4/)** — Good-only anomaly detection on `metal_nut` using frozen `EfficientNetB0` spatial patch embeddings + kNN (`100%` recall, `0.989` AUROC), anomaly heatmaps, and trade-off comparison ([report.md](task4/report.md)).

- **[design_choices.md](design_choices.md)** — Plain-English comparison of why each method was chosen over alternatives across Tasks 1–4.
