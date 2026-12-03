import os
import json
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

# RAW_DATA_DIR = "./dataset"
# PROCESSED_DIR = "./dataset/data_512"
# TARGET_SIZE = (512, 512)

# SPLITS = {
#     "train": os.path.join(RAW_DATA_DIR, "labels_classification_train_validation_test/classification_train.csv"),
#     "val": os.path.join(RAW_DATA_DIR, "labels_classification_train_validation_test/classification_validation.csv"),
#     "test": os.path.join(RAW_DATA_DIR, "labels_classification_train_validation_test/classification_test.csv"),
# }

# os.makedirs(PROCESSED_DIR, exist_ok=True)

# 1_ NIH and LIDC indixizzation
def NIH_LIDC_indexing(raw_data_path):
    print("Getting file image index from source dir")
    image_path_map = {}
    for root, _, files in os.walk(raw_data_path):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_path_map[f] = os.path.join(root, f)

    print(f"Found {len(image_path_map)} images. \n")
    return image_path_map

def load_split_csv(csv_path):
    # Get the DF
    df = pd.read_csv(csv_path) 

    # Binarization of categorical variables
    df['label'] = df['label'].astype("category").cat.codes.astype('int')
    df['is_LIDC'] = df['LIDC_ID'].astype("category").cat.codes.astype('int')    # -1=NaN, >=0=LIDC_ID
    df['is_LIDC'] = df['is_LIDC'] != -1

    return df

# Performing data resizing and EDA
def EDA(raw_data_path, splits, dst_dir, target_size):
    img_path_map = NIH_LIDC_indexing(raw_data_path)

    # Used to store information on the dataset, mean and std (for standardization) is computed only on Train Set to prevent data leakage
    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for split_name, csv_filename in splits.items():
        csv_path = csv_filename
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV non trovato: {csv_path}")
        
        df = load_split_csv(csv_path)
        
        fname_col = df.columns[0]
        df[fname_col] = df[fname_col].astype(str).str.strip()
        
        split_img_dir = os.path.join(dst_dir, split_name)
        os.makedirs(split_img_dir, exist_ok=True)

        # Report EDA
        n_tot = len(df)
        n_pos = int((df["label"] == 1).sum())
        n_neg = n_tot - n_pos
        lidc_pos = int((df["is_LIDC"] & (df["label"] == 1)).sum())
        nih_pos = int((~df["is_LIDC"] & (df["label"] == 1)).sum())
        nih_neg = int((~df["is_LIDC"] & (df["label"] == 0)).sum())

        print(f"=== SPLIT: {split_name.upper()} (Totale: {n_tot}) ===")
        print(f"  Classi   -> Nodule (1): {n_pos} ({n_pos/n_tot:.2%}) | No Finding (0): {n_neg} ({n_neg/n_tot:.2%})")
        print(f"  Sorgenti -> LIDC (positivi): {lidc_pos} | NIH positivi: {nih_pos} | NIH negativi: {nih_neg}")

        valid_rows = []
        for row in tqdm(df.itertuples(index=False), total=n_tot, desc=f"Resize {split_name}", ncols=100, ascii=True):
            fname = getattr(row, fname_col)
            src_path = img_path_map.get(fname)
            if src_path is None:
                continue
            
            dst_path = os.path.join(split_img_dir, fname)
            with Image.open(src_path) as img:
                img_resized = img.convert("RGB").resize(target_size, resample=Image.Resampling.LANCZOS)
                img_resized.save(dst_path, format="JPEG", quality=95)

                if split_name == "train":
                    arr = np.asarray(img_resized, dtype=np.float64)/255.0
                    pixel_sum += arr.sum(axis=(0, 1))
                    pixel_sq_sum += (arr ** 2).sum(axis=(0, 1))
                    total_pixels += target_size[0] * target_size[1]
            
            valid_rows.append({
                "filename": fname,
                "label": int(row.label),
                "is_LIDC": bool(row.is_LIDC)
            })

        pd.DataFrame(valid_rows).to_csv(os.path.join(dst_dir, f"{split_name}_clean.csv"), index=False)

    # Final statistic on Training set
    train_df = pd.read_csv(os.path.join(dst_dir, "train_clean.csv"))
    n_pos_train = int(train_df["label"].sum())
    n_neg_train = len(train_df) - n_pos_train

    mean = (pixel_sum / total_pixels).tolist()
    std = np.sqrt((pixel_sq_sum / total_pixels) - np.array(mean) ** 2).tolist()

    dataset_metadata = {
    "image_size": target_size,
    "train_mean": [round(m, 6) for m in mean],
    "train_std": [round(s, 6) for s in std],
    "train_pos": n_pos_train,
    "train_neg": n_neg_train,
    "pos_weight": round(n_neg_train / max(n_pos_train, 1), 4)
    }

    with open(os.path.join(dst_dir, "dataset_stats.json"), "w") as f:
        json.dump(dataset_metadata, f, indent=4)

    print("=== STATISTICHE SALVATE IN dataset_stats.json ===")
    print(json.dumps(dataset_metadata, indent=4))