import argparse
import os

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


def make_batch(image_path: str, mask_path: str, device: torch.device):
    """Prepare a single image+mask batch for the inpainting LDM."""
    image = np.array(Image.open(image_path).convert("RGB"))
    image = image.astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)  # (1, 3, H, W)
    image = torch.from_numpy(image)

    mask = np.array(Image.open(mask_path).convert("L"))
    mask = mask.astype(np.float32) / 255.0
    mask = mask[None, None]  # (1, 1, H, W)
    mask[mask < 0.5] = 0.0
    mask[mask >= 0.5] = 1.0
    mask = torch.from_numpy(mask)

    masked_image = (1.0 - mask) * image

    batch = {"image": image, "mask": mask, "masked_image": masked_image}
    for k in batch:
        batch[k] = batch[k].to(device=device)
        # map to [-1, 1]
        batch[k] = batch[k] * 2.0 - 1.0
    return batch


def load_inpainting_model(config_path: str, ckpt_path: str, device: torch.device):
    """Load the pretrained inpainting LDM from config and checkpoint."""
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"], strict=False)

    model = model.to(device)
    model.eval()
    sampler = DDIMSampler(model)
    return model, sampler


@torch.no_grad()
def inpaint_image(
    image_path: str,
    mask_path: str,
    out_path: str,
    config_path: str,
    ckpt_path: str,
    steps: int = 50,
):
    """Run inpainting for a single image+mask pair and save result."""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model, sampler = load_inpainting_model(config_path, ckpt_path, device)

    with model.ema_scope():
        batch = make_batch(image_path, mask_path, device=device)

        # encode masked image and concat downsampled mask
        c = model.cond_stage_model.encode(batch["masked_image"])
        cc = torch.nn.functional.interpolate(batch["mask"], size=c.shape[-2:])
        c = torch.cat((c, cc), dim=1)

        # one less channel because the mask is concatenated to the conditioning
        shape = (c.shape[1] - 1,) + c.shape[2:]

        samples_ddim, _ = sampler.sample(
            S=steps,
            conditioning=c,
            batch_size=c.shape[0],
            shape=shape,
            verbose=False,
        )
        x_samples_ddim = model.decode_first_stage(samples_ddim)

        # convert back from [-1, 1] to [0, 1]
        image = torch.clamp((batch["image"] + 1.0) / 2.0, min=0.0, max=1.0)
        mask = torch.clamp((batch["mask"] + 1.0) / 2.0, min=0.0, max=1.0)
        predicted_image = torch.clamp((x_samples_ddim + 1.0) / 2.0, min=0.0, max=1.0)

        # blend original image and prediction using the mask
        inpainted = (1.0 - mask) * image + mask * predicted_image
        inpainted = inpainted.cpu().numpy().transpose(0, 2, 3, 1)[0] * 255.0
        inpainted = inpainted.astype(np.uint8)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    Image.fromarray(inpainted).save(out_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone inference script for the Latent Diffusion Inpainting model.",
    )
    parser.add_argument("--image", type=str, required=True, help="Path to input image (.png)")
    parser.add_argument("--mask", type=str, required=True, help="Path to binary mask image (.png)")
    parser.add_argument("--out", type=str, required=True, help="Path to save the inpainted result")
    parser.add_argument(
        "--config",
        type=str,
        default="models/ldm/inpainting_big/config.yaml",
        help="Path to inpainting model config.yaml",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/ldm/inpainting_big/last.ckpt",
        help="Path to inpainting model checkpoint (.ckpt)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of DDIM sampling steps",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    inpaint_image(
        image_path=args.image,
        mask_path=args.mask,
        out_path=args.out,
        config_path=args.config,
        ckpt_path=args.ckpt,
        steps=args.steps,
    )
