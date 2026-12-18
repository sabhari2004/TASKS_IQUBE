import os                                                    # For cross-platform file paths
from concurrent.futures import ThreadPoolExecutor, as_completed  # Download multiple files in parallel for speed
import pandas as pd                                            # For tabular metadata and stratified split summary
import requests                                                # For downloading files from Hugging Face over HTTPS
from PIL import Image                                          # For reading image width, height, and color mode
import matplotlib.pyplot as plt                                  # For saving the dataset exploration figure
from sklearn.model_selection import train_test_split           # For stratified splitting without class imbalance drift

# Public Hugging Face mirror of MVTec AD (allows downloading only metal_nut instead of the full multi-GB archive)
HF_TREE_URL = "https://huggingface.co/api/datasets/foersben/mvtec-ad/tree/main/metal_nut?recursive=true"
HF_RAW_BASE = "https://huggingface.co/datasets/foersben/mvtec-ad/resolve/main/"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))        # Folder containing prepare_data.py
DATA_DIR = os.path.join(SCRIPT_DIR, "data")                    # Local cache folder for downloaded dataset files


def download_one(item, session):
    """Download a single dataset file unless it already exists locally with matching size."""
    rel_path = item["path"]                                    # Remote path like metal_nut/train/good/000.png
    local_path = os.path.join(DATA_DIR, rel_path)              # Local destination path
    if os.path.exists(local_path) and os.path.getsize(local_path) == item["size"]:
        return local_path                                      # Skip re-download if file is already intact

    os.makedirs(os.path.dirname(local_path), exist_ok=True)    # Create parent folders if missing
    url = HF_RAW_BASE + rel_path                               # Full download URL
    resp = session.get(url, timeout=30)                        # Fetch file bytes
    resp.raise_for_status()                                    # Fail loudly if HTTP error occurs
    with open(local_path, "wb") as f:
        f.write(resp.content)                                  # Save file to disk
    return local_path


def download_metal_nut():
    """Download MVTec AD metal_nut category from Hugging Face if not already local."""
    print("Checking MVTec AD (metal_nut) file list...")
    resp = requests.get(HF_TREE_URL, timeout=30)               # Query Hugging Face API for file list & sizes
    resp.raise_for_status()
    files = [x for x in resp.json() if x["type"] == "file"]    # Keep files only (skip directory entries)

    os.makedirs(DATA_DIR, exist_ok=True)
    with requests.Session() as session:                        # Reuse TCP connections across downloads
        with ThreadPoolExecutor(max_workers=8) as pool:        # 8 threads download 430 files much faster
            futures = [pool.submit(download_one, item, session) for item in files]
            for i, fut in enumerate(as_completed(futures), 1):
                fut.result()                                   # Raise any download error immediately
                if i % 100 == 0 or i == len(futures):
                    print(f"Downloaded/verified {i}/{len(files)} files")


def build_catalog():
    """Scan train/ and test/ images (excluding ground_truth masks) and verify metadata."""
    root = os.path.join(DATA_DIR, "metal_nut")
    rows = []                                                  # Collect one metadata dict per image

    for orig_split in ["train", "test"]:                       # MVTec stores good-only in train/, mixed in test/
        split_dir = os.path.join(root, orig_split)
        for subtype in sorted(os.listdir(split_dir)):          # Subfolders: good, bent, color, flip, scratch
            sub_dir = os.path.join(split_dir, subtype)
            if not os.path.isdir(sub_dir):
                continue
            for fname in sorted(os.listdir(sub_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue                                   # Skip non-image files
                fpath = os.path.join(sub_dir, fname)
                rel_path = os.path.relpath(fpath, SCRIPT_DIR).replace("\\", "/")  # Portable relative path
                label = 0 if subtype == "good" else 1          # Binary target: 0 = good, 1 = defective
                label_name = "good" if label == 0 else "defective"

                # Find matching pixel-level ground-truth mask if the image is defective
                mask_rel = ""
                if label == 1:
                    stem = os.path.splitext(fname)[0]
                    mask_path = os.path.join(root, "ground_truth", subtype, f"{stem}_mask.png")
                    if os.path.exists(mask_path):
                        mask_rel = os.path.relpath(mask_path, SCRIPT_DIR).replace("\\", "/")

                with Image.open(fpath) as img:
                    w, h = img.size                            # Verify image dimensions
                    mode = img.mode                            # Verify color channels (RGB)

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
    Why: A supervised classifier needs defective examples in train and val too.
    """
    # Step 1: Split 60% train vs 40% temp, preserving proportions of every subtype
    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=0.40,
        random_state=seed,
        stratify=df["subtype"],
    )
    # Step 2: Split the 40% temp evenly into 20% val and 20% test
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

    # Leakage verification: assert no image appears in more than one split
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

    # Top-left: overall good vs defective bar chart
    ax_bin = fig.add_subplot(gs[0, :2])
    counts_bin = df["label_name"].value_counts()
    ax_bin.bar(counts_bin.index, counts_bin.values, color=["#2ca02c", "#d62728"])
    ax_bin.set_title("Good vs Defective Balance (Total = 335)")
    ax_bin.set_ylabel("Image Count")
    for i, v in enumerate(counts_bin.values):
        ax_bin.text(i, v + 4, str(v), ha="center", fontweight="bold")
    ax_bin.set_ylim(0, max(counts_bin.values) * 1.18)

    # Top-right: stacked bars showing each subtype is balanced across train/val/test
    ax_sub = fig.add_subplot(gs[0, 2:])
    ct = pd.crosstab(df["subtype"], df["split"])[["train", "val", "test"]]
    ct.plot(kind="bar", stacked=True, ax=ax_sub, color=["#1f77b4", "#ff7f0e", "#9467bd"])
    ax_sub.set_title("Subtype Distribution Across Leak-Free Splits (60/20/20)")
    ax_sub.set_xlabel("")
    ax_sub.set_ylabel("Image Count")
    ax_sub.tick_params(axis="x", rotation=0)

    # Bottom row: display one example of good and each defect type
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
    download_metal_nut()                                       # 1. Ensure dataset is downloaded locally
    df = build_catalog()                                       # 2. Scan images & inspect shapes
    df = create_leak_free_splits(df, seed=42)                  # 3. Create leak-free stratified splits

    splits_csv = os.path.join(SCRIPT_DIR, "splits.csv")
    df.to_csv(splits_csv, index=False)                         # 4. Persist splits so Tasks 2 and 4 share exact splits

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

    save_exploration_plot(df)                                  # 5. Save visual summary
    print(f"\nSaved splits manifest: {splits_csv}")
