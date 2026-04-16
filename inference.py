import argparse
import torch
import cv2
import numpy as np
from torch.cuda.amp import autocast
from torchvision import transforms
import torch.nn.functional as F

from models.model import ViolenceClassifier

LABELS = {0: "NonViolence", 1: "Violence"}

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                         std=[0.22803, 0.22145, 0.216989]),
])


def load_clip(path, clip_len=16, frame_size=112):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= clip_len:
        indices = list(range(total)) + [total - 1] * (clip_len - total)
    else:
        center = total // 2
        start = max(0, center - clip_len // 2)
        indices = list(range(start, start + clip_len))

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames


def predict(model, video_path, device, clip_len=16):
    frames = load_clip(video_path, clip_len=clip_len)
    clip = torch.stack([TRANSFORM(f) for f in frames])
    clip = clip.permute(1, 0, 2, 3).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad(), autocast():
        logits = model(clip)
        probs = F.softmax(logits, dim=1).squeeze()

    label_idx = probs.argmax().item()
    return LABELS[label_idx], probs[label_idx].item(), probs.cpu().numpy()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViolenceClassifier().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)

    label, confidence, probs = predict(model, args.video, device)

    print(f"video   : {args.video}")
    print(f"result  : {label}")
    print(f"confidence: {confidence:.4f}")
    print(f"NonViolence: {probs[0]:.4f}  Violence: {probs[1]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    args = parser.parse_args()
    main(args)
