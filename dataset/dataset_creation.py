import os
import json
import pandas as pd
from PIL import Image

import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2


DATA_DIR = os.path.join("dataset", "data_512")
STATS_PATH = (
    os.path.join(DATA_DIR, "dataset_stats.json")
    if os.path.exists(os.path.join(DATA_DIR, "dataset_stats.json"))
    else "dataset_stats.json"
)


def load_stats(stats_path=STATS_PATH):
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"File with metrics not found at: {stats_path}")
    with open(stats_path, "r", encoding="utf-8") as f:
        return json.load(f)

""" 
Transformation pipeline to data augmentation (only on train set)
"""
def get_transforms(train_mean, train_std):
    train_transform = v2.Compose([
        # v2.ToImage(),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomAffine(
            degrees=10,                 # Rotation of (-10° / +10°)
            translate=(0.05, 0.05),     # Traslation of max 5%
            scale=(0.95, 1.05)          # Zoom of +/- 5%
        ),
        v2.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),
        v2.ToDtype(torch.float32, scale=True),          # scale is needed to maintain the standardization [0.0, 1.0], otherwise values would be in range [0.0, 255.0]
        v2.Normalize(mean=train_mean, std=train_std)
    ]) 

    eval_transform = v2.Compose([
        # v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=train_mean, std=train_std)
    ])
    return train_transform, eval_transform

"""
Creating the Pytorch dataset with the 512x512 chest images
"""
class ChestDataset(Dataset):
    def __init__(self, csv_split_path, img_dir, cpu_transform=None, gpu_transform=None):
        self.df = pd.read_csv(csv_split_path)
        self.img_dir = img_dir
        self.cpu_transform = cpu_transform
        self.gpu_transform = gpu_transform
        
        self.filenames = self.df.iloc[:, 0].astype(str).tolist()
        self.labels = self.df['label'].astype(float).tolist()

    # Get the number of imgs 
    def __len__(self):
        return len(self.df)

    # Obtain the image with index idx
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.filenames[idx])
        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.cpu_transform is not None:
            image = self.cpu_transform(image)
        
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return image, label

    @torch.no_grad()
    def _gpu_transform(self, images):
        if self.gpu_transform is not None:
            return self.gpu_transform(images)
        return images

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
"""
Build and return dataloader for Train, Test and Validation + stats
"""
def create_dataloaders(batch_size=16, num_workers=4, seed = 42):
    stats = load_stats()       # json with: dimension of train, test and val; mean and std; n. positives and n. negatives.
    gpu_train_tf, gpu_eval_tf = get_transforms(stats["train_mean"], stats['train_std'])

    cpu_transform = v2.ToImage()

    datasets = {
        "train": ChestDataset(
            csv_split_path=os.path.join(DATA_DIR, "train_clean.csv"),
            img_dir=os.path.join(DATA_DIR, "train"),
            cpu_transform=cpu_transform,
            gpu_transform=gpu_train_tf
        ),
        "val": ChestDataset(
            csv_split_path=os.path.join(DATA_DIR, "val_clean.csv"),
            img_dir=os.path.join(DATA_DIR, "val"),
            cpu_transform=cpu_transform,
            gpu_transform=gpu_eval_tf
        ),
        "test": ChestDataset(
            csv_split_path=os.path.join(DATA_DIR, "test_clean.csv"),
            img_dir=os.path.join(DATA_DIR, "test"),
            cpu_transform=cpu_transform,
            gpu_transform=gpu_eval_tf
        ),
    }

    g = torch.Generator()
    g.manual_seed(seed)

    loaders = {
        "train": DataLoader(
            datasets["train"],          
            batch_size=batch_size,      # number of samples per batch
            shuffle=True,               # at every epoch the samples are reshuffled
            num_workers=num_workers,    # number of sub-processes at work for data loading (if 0 ==> data are loaded in the main process)
            pin_memory=True,            # the DataLoader copy Tensors into the CUDA pinned memory before running them
            drop_last=True,             # if the last batch is incomplete ==> drop it
            persistent_workers=True,
            prefetch_factor=2,
            worker_init_fn=seed_worker, # 
            generator=g,                # in this way the batch order will be identical at every run
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        ),
    }

    return loaders, stats