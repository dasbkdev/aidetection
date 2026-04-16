import argparse
import torch
from safetensors.torch import save_file

from models.model import ViolenceClassifier


def main(args):
    device = torch.device("cpu")
    model = ViolenceClassifier()
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    tensors = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, args.output)
    print(f"saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--output", type=str, default="violence_classifier.safetensors")
    args = parser.parse_args()
    main(args)
