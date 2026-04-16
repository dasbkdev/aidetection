import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.cuda.amp import autocast
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from data.dataset import get_loaders
from models.model import ViolenceClassifier


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    for clips, labels in tqdm(loader, desc="evaluating"):
        clips = clips.to(device)
        with autocast():
            outputs = model(clips)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(preds, labels, save_path="confusion_matrix.png"):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["NonViolence", "Violence"],
        yticklabels=["NonViolence", "Violence"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"saved to {save_path}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader = get_loaders(args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers)

    model = ViolenceClassifier().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)

    preds, labels = evaluate(model, val_loader, device)

    print("\n" + classification_report(labels, preds, target_names=["NonViolence", "Violence"]))
    plot_confusion_matrix(preds, labels, save_path=args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output", type=str, default="confusion_matrix.png")
    args = parser.parse_args()
    main(args)
