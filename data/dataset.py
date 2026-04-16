import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ViolenceDataset(Dataset):
    def __init__(self, root_dir, split="train", clip_len=16, frame_size=112):
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.samples = []

        violence_dir = os.path.join(root_dir, split, "Violence")
        non_violence_dir = os.path.join(root_dir, split, "NonViolence")

        for fname in os.listdir(violence_dir):
            if fname.endswith(".mp4") or fname.endswith(".avi"):
                self.samples.append((os.path.join(violence_dir, fname), 1))

        for fname in os.listdir(non_violence_dir):
            if fname.endswith(".mp4") or fname.endswith(".avi"):
                self.samples.append((os.path.join(non_violence_dir, fname), 0))

        if split == "train":
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                                     std=[0.22803, 0.22145, 0.216989]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                                     std=[0.22803, 0.22145, 0.216989]),
            ])

    def __len__(self):
        return len(self.samples)

    def _load_clip(self, path):
        cap = cv2.VideoCapture(path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= self.clip_len:
            indices = list(range(total_frames)) + [total_frames - 1] * (self.clip_len - total_frames)
        else:
            start = np.random.randint(0, total_frames - self.clip_len)
            indices = list(range(start, start + self.clip_len))

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()
        return frames

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        frames = self._load_clip(path)
        clip = torch.stack([self.transform(f) for f in frames])
        clip = clip.permute(1, 0, 2, 3)
        return clip, label


def get_loaders(root_dir, batch_size=8, num_workers=4):
    train_dataset = ViolenceDataset(root_dir, split="train")
    val_dataset = ViolenceDataset(root_dir, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
