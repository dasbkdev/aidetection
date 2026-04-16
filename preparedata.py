import os
import shutil
import random
import argparse


def split_class(src_dir, train_dir, val_dir, val_ratio=0.2, seed=42):
    random.seed(seed)
    files = [f for f in os.listdir(src_dir) if f.endswith((".mp4", ".avi"))]
    random.shuffle(files)

    n_val = int(len(files) * val_ratio)
    val_files = set(files[:n_val])

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for fname in files:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(val_dir if fname in val_files else train_dir, fname)
        shutil.copy2(src, dst)

    print(f"{os.path.basename(src_dir)}: {len(files) - n_val} train, {n_val} val")


def main(args):
    base = args.src

    for cls in ["Violence", "NonViolence"]:
        src = os.path.join(base, cls)
        split_class(
            src,
            train_dir=os.path.join("data", "train", cls),
            val_dir=os.path.join("data", "val", cls),
            val_ratio=args.val_ratio,
        )

    print("done. structure:")
    for split in ["train", "val"]:
        for cls in ["Violence", "NonViolence"]:
            path = os.path.join("data", split, cls)
            count = len(os.listdir(path))
            print(f"  data/{split}/{cls}: {count} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    args = parser.parse_args()
    main(args)
