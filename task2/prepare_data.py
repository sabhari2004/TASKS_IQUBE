import os                                                    # Build folder and file paths safely
from concurrent.futures import ThreadPoolExecutor, as_completed  # Download several images at once to save time
import pandas as pd                                            # Store image info in a table and save splits.csv
import requests                                                # Download dataset files over HTTPS
from PIL import Image                                          # Open images to check width, height, and channels
import matplotlib.pyplot as plt                                  # Draw and save the dataset summary chart
from sklearn.model_selection import train_test_split           # Split data evenly across every defect type

# Links to download only the metal_nut folder from Hugging Face
HF_TREE_URL = "https://huggingface.co/api/datasets/foersben/mvtec-ad/tree/main/metal_nut?recursive=true"
HF_RAW_BASE = "https://huggingface.co/datasets/foersben/mvtec-ad/resolve/main/"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))        # Folder where this script lives
DATA_DIR = os.path.join(SCRIPT_DIR, "data")                    # Folder where images will be saved


def download_one(item, session):
    """Download one file unless we already have it with the right size."""
    rel_path = item["path"]                                    # File path inside the dataset
    local_path = os.path.join(DATA_DIR, rel_path)              # Where to save it on our computer
    if os.path.exists(local_path) and os.path.getsize(local_path) == item["size"]:
        return local_path                                      # Skip download if file is already saved

    os.makedirs(os.path.dirname(local_path), exist_ok=True)    # Create folders if they don't exist yet
    resp = session.get(HF_RAW_BASE + rel_path, timeout=30)     # Download the file
    resp.raise_for_status()                                    # Stop with an error if download fails
    with open(local_path, "wb") as f:
        f.write(resp.content)                                  # Write image bytes to disk
    return local_path


def download_metal_nut():
    """Download all metal_nut files from Hugging Face if missing."""
    print("Checking MVTec AD (metal_nut) file list...")
    resp = requests.get(HF_TREE_URL, timeout=30)               # Ask Hugging Face for the list of files
    resp.raise_for_status()
    files = [x for x in resp.json() if x["type"] == "file"]    # Keep actual files, skip folder entries

    os.makedirs(DATA_DIR, exist_ok=True)
    with requests.Session() as session:                        # Reuse connection for faster downloads
        with ThreadPoolExecutor(max_workers=8) as pool:        # Download 8 files at a time
            futures = [pool.submit(download_one, item, session) for item in files]
            for i, fut in enumerate(as_completed(futures), 1):
                fut.result()                                   # Check that each download succeeded
                if i % 100 == 0 or i == len(futures):
                    print(f"Downloaded/verified {i}/{len(files)} files")


def build_catalog():
    """List every train/test image along with its label, defect type, and size."""
    root = os.path.join(DATA_DIR, "metal_nut")
    rows = []

    for orig_split in ["train", "test"]:                       # MVTec train/ has only good; test/ has good + defects
        split_dir = os.path.join(root, orig_split)
        for subtype in sorted(os.listdir(split_dir)):          # Folders: good, bent, color, flip, scratch
            sub_dir = os.path.join(split_dir, subtype)
            if not os.path.isdir(sub_dir):
                continue
            for fname in sorted(os.listdir(sub_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue                                   # Ignore non-image files
                fpath = os.path.join(sub_dir, fname)
                rel_path = os.path.relpath(fpath, SCRIPT_DIR).replace("\\", "/")
                label = 0 if subtype == "good" else 1          # 0 = good part, 1 = defective part
                label_name = "good" if label == 0 else "defective"

                # Find matching defect mask image if this part is defective
                mask_rel = ""
                if label == 1:
                    stem = os.path.splitext(fname)[0]
                    mask_path = os.path.join(root, "ground_truth", subtype, f"{stem}_mask.png")
                    if os.path.exists(mask_path):
                        mask_rel = os.path.relpath(mask_path, SCRIPT_DIR).replace("\\", "/")

                with Image.open(fpath) as img:
                    w, h = img.size                            # Check image width and height
                    mode = img.mode                            # Check color format (RGB)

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
    Combine all images first, then split 60% train / 20% val / 20% test.
    Why: MVTec's original train folder has zero defects, so we need defects in train and val too.
    """
    # Split 60% for training, keeping the same mix of defect types in each group
    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=0.40,
        random_state=seed,
        stratify=df["subtype"],
    )
    # Split the remaining 40% in half -> 20% validation and 20% test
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

    # Double-check no image accidentally ended up in two splits
    train_paths = set(df.loc[df["split"] == "train", "rel_path"])
    val_paths = set(df.loc[df["split"] == "val", "rel_path"])
    test_paths = set(df.loc[df["split"] == "test", "rel_path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert len(train_paths) + len(val_paths) + len(test_paths) == len(df)
    return df


def save_exploration_plot(df):
    """Draw a chart of image counts and show one sample of each defect type."""
    fig = plt.figure(figsize=(13, 5))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.1])

    # Top-left chart: total good vs defective count
    ax_bin = fig.add_subplot(gs[0, :2])
    counts_bin = df["label_name"].value_counts()
    ax_bin.bar(counts_bin.index, counts_bin.values, color=["#2ca02c", "#d62728"])
    ax_bin.set_title("Good vs Defective Balance (Total = 335)")
    ax_bin.set_ylabel("Image Count")
    for i, v in enumerate(counts_bin.values):
        ax_bin.text(i, v + 4, str(v), ha="center", fontweight="bold")
    ax_bin.set_ylim(0, max(counts_bin.values) * 1.18)

    # Top-right chart: counts per defect type across train, val, and test
    ax_sub = fig.add_subplot(gs[0, 2:])
    ct = pd.crosstab(df["subtype"], df["split"])[["train", "val", "test"]]
    ct.plot(kind="bar", stacked=True, ax=ax_sub, color=["#1f77b4", "#ff7f0e", "#9467bd"])
    ax_sub.set_title("Subtype Distribution Across Leak-Free Splits (60/20/20)")
    ax_sub.set_xlabel("")
    ax_sub.set_ylabel("Image Count")
    ax_sub.tick_params(axis="x", rotation=0)

    # Bottom row: show one sample photo for good and each defect type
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
    download_metal_nut()                                       # Step 1: Download images if needed
    df = build_catalog()                                       # Step 2: Scan images and check sizes
    df = create_leak_free_splits(df, seed=42)                  # Step 3: Build clean train/val/test splits

    splits_csv = os.path.join(SCRIPT_DIR, "splits.csv")
    df.to_csv(splits_csv, index=False)                         # Step 4: Save splits so Tasks 2 and 4 use the same ones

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

    save_exploration_plot(df)                                  # Step 5: Save summary chart
    print(f"\nSaved splits manifest: {splits_csv}")
