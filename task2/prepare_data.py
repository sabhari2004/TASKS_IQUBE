import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

HF_TREE_URL = "https://huggingface.co/api/datasets/foersben/mvtec-ad/tree/main/metal_nut?recursive=true"
HF_RAW_BASE = "https://huggingface.co/datasets/foersben/mvtec-ad/resolve/main/"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


def download_one(item, session):
    rel_path = item["path"]  # e.g., metal_nut/train/good/000.png
    local_path = os.path.join(DATA_DIR, rel_path)
    if os.path.exists(local_path) and os.path.getsize(local_path) == item["size"]:
        return local_path

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    url = HF_RAW_BASE + rel_path
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    with open(local_path, "wb") as f:
        f.write(resp.content)
    return local_path


def download_metal_nut():
    """Download MVTec AD metal_nut category from Hugging Face if not already local."""
    print("Checking MVTec AD (metal_nut) file list...")
    resp = requests.get(HF_TREE_URL, timeout=30)
    resp.raise_for_status()
    files = [x for x in resp.json() if x["type"] == "file"]

    os.makedirs(DATA_DIR, exist_ok=True)
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(download_one, item, session) for item in files]
            for i, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if i % 100 == 0 or i == len(futures):
                    print(f"Downloaded/verified {i}/{len(files)} files")


def build_catalog():
    """Scan train/ and test/ images (excluding ground_truth masks) and verify metadata."""
    root = os.path.join(DATA_DIR, "metal_nut")
    rows = []

    for orig_split in ["train", "test"]:
        split_dir = os.path.join(root, orig_split)
        for subtype in sorted(os.listdir(split_dir)):
            sub_dir = os.path.join(split_dir, subtype)
            if not os.path.isdir(sub_dir):
                continue
            for fname in sorted(os.listdir(sub_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                fpath = os.path.join(sub_dir, fname)
                rel_path = os.path.relpath(fpath, SCRIPT_DIR).replace("\\", "/")
                label = 0 if subtype == "good" else 1
                label_name = "good" if label == 0 else "defective"

                # Find matching ground-truth mask if defective
                mask_rel = ""
                if label == 1:
                    stem = os.path.splitext(fname)[0]
                    mask_path = os.path.join(root, "ground_truth", subtype, f"{stem}_mask.png")
                    if os.path.exists(mask_path):
                        mask_rel = os.path.relpath(mask_path, SCRIPT_DIR).replace("\\", "/")

                with Image.open(fpath) as img:
                    w, h = img.size
                    mode = img.mode

                rows.append({
                    "rel_path": rel_path,
                    "orig_split": orig_split,
                    "subtype": subtype,
                    "label": label,
                    "label_name": label_name,
                    "mask_rel_path": mask_rel,
                    "width": w,
                    "height": h,
                    "mode": mode,
                })

    return pd.DataFrame(rows)


def create_leak_free_splits(df, seed=42):
    """
    Pool MVTec train (good-only) and test (good + defective), then perform
    stratified 60% train / 20% val / 20% test split by defect subtype.
    """
    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=0.40,
        random_state=seed,
        stratify=df["subtype"],
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=df.loc[temp_idx, "subtype"],
    )

    df = df.copy()
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    # Leakage verification: ensure disjoint file paths across all three splits
    train_paths = set(df.loc[df["split"] == "train", "rel_path"])
    val_paths = set(df.loc[df["split"] == "val", "rel_path"])
    test_paths = set(df.loc[df["split"] == "test", "rel_path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert len(train_paths) + len(val_paths) + len(test_paths) == len(df)
    return df


def save_exploration_plot(df):
    """Save a summary plot of class/subtype counts and sample images."""
    fig = plt.figure(figsize=(13, 5))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.1])

    # Top row: left = good vs defective, right = subtype breakdown by split
    ax_bin = fig.add_subplot(gs[0, :2])
    counts_bin = df["label_name"].value_counts()
    ax_bin.bar(counts_bin.index, counts_bin.values, color=["#2ca02c", "#d62728"])
    ax_bin.set_title("Good vs Defective Balance (Total = 335)")
    ax_bin.set_ylabel("Image Count")
    for i, v in enumerate(counts_bin.values):
        ax_bin.text(i, v + 4, str(v), ha="center", fontweight="bold")
    ax_bin.set_ylim(0, max(counts_bin.values) * 1.18)

    ax_sub = fig.add_subplot(gs[0, 2:])
    ct = pd.crosstab(df["subtype"], df["split"])[["train", "val", "test"]]
    ct.plot(kind="bar", stacked=True, ax=ax_sub, color=["#1f77b4", "#ff7f0e", "#9467bd"])
    ax_sub.set_title("Subtype Distribution Across Leak-Free Splits (60/20/20)")
    ax_sub.set_xlabel("")
    ax_sub.set_ylabel("Image Count")
    ax_sub.tick_params(axis="x", rotation=0)

    # Bottom row: one sample image per category
    subtypes = ["good", "bent", "color", "flip", "scratch"]
    for col, st in enumerate(subtypes):
        ax = fig.add_subplot(gs[1, col])
        sample_rel = df[df["subtype"] == st].iloc[0]["rel_path"]
        img = Image.open(os.path.join(SCRIPT_DIR, sample_rel))
        ax.imshow(img)
        ax.set_title(f"{st} (n={(df['subtype'] == st).sum()})")
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(SCRIPT_DIR, "data_exploration.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved exploration plot: {out_path}")


if __name__ == "__main__":
    download_metal_nut()
    df = build_catalog()
    df = create_leak_free_splits(df, seed=42)

    splits_csv = os.path.join(SCRIPT_DIR, "splits.csv")
    df.to_csv(splits_csv, index=False)

    print("\n=== Dataset Exploration (MVTec AD: metal_nut) ===")
    print(f"Total images: {len(df)}")
    print("Image resolutions:", df[["width", "height", "mode"]].drop_duplicates().to_dict("records"))
    print("\nOriginal MVTec folder counts:")
    print(pd.crosstab(df["orig_split"], df["subtype"], margins=True))
    print("\nGood vs Defective overall:")
    print(df["label_name"].value_counts())
    print("\nNew Leak-Free Split counts (by subtype):")
    print(pd.crosstab(df["split"], df["subtype"], margins=True).loc[["train", "val", "test", "All"]])
    print("\nNew Leak-Free Split counts (Good vs Defective):")
    print(pd.crosstab(df["split"], df["label_name"], margins=True).loc[["train", "val", "test", "All"]])

    save_exploration_plot(df)
    print(f"\nSaved splits manifest: {splits_csv}")
