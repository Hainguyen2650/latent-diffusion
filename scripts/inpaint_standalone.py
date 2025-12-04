#!/usr/bin/env python3
"""Standalone Latent Diffusion inpainting script.

Run this file from the project root to inpaint a single image/mask pair using a
pretrained LDM inpainting checkpoint.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone LDM inpainting script.")
    parser.add_argument("--image", required=True, type=Path, help="Path to the RGB image.")
    parser.add_argument("--mask", required=True, type=Path,
                        help="Path to binary mask where 1=inpaint region.")
    parser.add_argument("--output", required=True, type=Path, help="Where to save the result.")
    parser.add_argument("--config", type=Path,
                        default=Path("models/ldm/inpainting_big/config.yaml"),
                        help="Model config to load.")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("models/ldm/inpainting_big/last.ckpt"),
                        help="Checkpoint with pretrained weights.")
    parser.add_argument("--steps", type=int, default=50, help="Number of DDIM steps.")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta (0.0 = deterministic).")
    parser.add_argument("--device", type=str, default="auto",
                        help="`cuda`, `cpu`, or `auto` (default).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    config = OmegaConf.load(str(config_path))
    model = instantiate_from_config(config.model)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)

    model.eval()
    return model.to(device)


def load_image_and_mask(image_path: Path, mask_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    image = torch.from_numpy(image[None].transpose(0, 3, 1, 2))

    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
    mask = (mask >= 0.5).astype(np.float32)
    mask = torch.from_numpy(mask[None, None])

    return image, mask


def make_batch(image_path: Path, mask_path: Path, device: torch.device):
    image, mask = load_image_and_mask(image_path, mask_path)
    masked = (1.0 - mask) * image

    batch = {"image": image, "mask": mask, "masked_image": masked}
    for key, value in batch.items():
        value = value.to(device=device)
        batch[key] = value * 2.0 - 1.0  # map to [-1, 1]
    return batch


def run_inpainting(model, sampler, batch, steps: int, eta: float) -> np.ndarray:
    conditioning = model.cond_stage_model.encode(batch["masked_image"])
    mask_down = torch.nn.functional.interpolate(batch["mask"], size=conditioning.shape[-2:])
    conditioning = torch.cat((conditioning, mask_down), dim=1)

    shape = (conditioning.shape[1] - 1,) + conditioning.shape[2:]
    samples, _ = sampler.sample(S=steps,
                                conditioning=conditioning,
                                batch_size=conditioning.shape[0],
                                shape=shape,
                                verbose=False,
                                eta=eta)
    decoded = model.decode_first_stage(samples)

    image = torch.clamp((batch["image"] + 1.0) / 2.0, 0.0, 1.0)
    mask = torch.clamp((batch["mask"] + 1.0) / 2.0, 0.0, 1.0)
    prediction = torch.clamp((decoded + 1.0) / 2.0, 0.0, 1.0)

    inpainted = (1.0 - mask) * image + mask * prediction
    result = inpainted[0].permute(1, 2, 0).cpu().numpy()
    return (result * 255).astype(np.uint8)


def main():
    args = parse_args()
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = load_model(args.config, args.checkpoint, device)
    sampler = DDIMSampler(model)
    batch = make_batch(args.image, args.mask, device)

    ema_context = model.ema_scope if hasattr(model, "ema_scope") else nullcontext
    with torch.no_grad():
        with ema_context():
            output = run_inpainting(model, sampler, batch, steps=args.steps, eta=args.eta)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(args.output)
    print(f"Inpainted image written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
