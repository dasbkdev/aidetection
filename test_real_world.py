import os
import argparse
import torch

from inference import predict
from models.model import ViolenceClassifier


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViolenceClassifier().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)

    results = []

    for category in ["violence", "non_violence"]:
        folder = os.path.join(args.videos_dir, category)
        if not os.path.exists(folder):
            continue

        expected = "Violence" if category == "violence" else "NonViolence"

        for fname in os.listdir(folder):
            if not (fname.endswith(".mp4") or fname.endswith(".avi")):
                continue

            path = os.path.join(folder, fname)
            label, confidence, _ = predict(model, path, device)
            correct = label == expected

            results.append({
                "file": fname,
                "expected": expected,
                "predicted": label,
                "confidence": confidence,
                "correct": correct,
            })

            status = "OK" if correct else "FAIL"
            print(f"[{status}] {fname} -> {label} ({confidence:.3f})")

    total = len(results)
    correct = sum(r["correct"] for r in results)
    print(f"\nreal-world accuracy: {correct}/{total} = {correct/total:.4f}" if total else "no videos found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=str, default="real_world_videos")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    args = parser.parse_args()
    main(args)
