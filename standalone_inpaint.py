#!/usr/bin/env python3
"""
Standalone Latent Diffusion Model (LDM) Inpainting Script

This script performs image inpainting using a pre-trained Latent Diffusion Model.
It can process single image-mask pairs or batch process multiple pairs from a directory.

Usage:
    # Single image-mask pair
    python standalone_inpaint.py --image path/to/image.png --mask path/to/mask.png --output path/to/output.png

    # Batch processing from directory
    python standalone_inpaint.py --indir path/to/images/ --outdir path/to/outputs/

    # With custom model path
    python standalone_inpaint.py --image img.png --mask mask.png --output out.png --ckpt path/to/model.ckpt

Requirements:
    - PyTorch
    - PIL/Pillow
    - numpy
    - omegaconf
    - tqdm
"""

import argparse
import os
import sys
import glob
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from tqdm import tqdm

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


class LDMInpainter:
    """Standalone LDM Inpainting Model"""
    
    def __init__(
        self,
        config_path: str = "models/ldm/inpainting_big/config.yaml",
        ckpt_path: str = "models/ldm/inpainting_big/last.ckpt",
        device: Optional[str] = None,
        steps: int = 50,
        eta: float = 0.0
    ):
        """
        Initialize the inpainting model.
        
        Args:
            config_path: Path to model configuration YAML file
            ckpt_path: Path to model checkpoint file
            device: Device to run on ('cuda', 'cpu', or None for auto-detect)
            steps: Number of DDIM sampling steps
            eta: DDIM eta parameter (0.0 for deterministic)
        """
        self.steps = steps
        self.eta = eta
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load configuration
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        self.config = OmegaConf.load(config_path)
        
        # Load model
        print("Loading model...")
        self.model = instantiate_from_config(self.config.model)
        
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        
        self.model.load_state_dict(state_dict, strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Initialize sampler
        self.sampler = DDIMSampler(self.model)
        
        print("Model loaded successfully!")
    
    def preprocess_image_mask(
        self,
        image_path: str,
        mask_path: str
    ) -> dict:
        """
        Preprocess image and mask for inpainting.
        
        Args:
            image_path: Path to input image
            mask_path: Path to mask image (white = inpaint region, black = keep)
        
        Returns:
            Dictionary containing preprocessed tensors
        """
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image = np.array(image).astype(np.float32) / 255.0
        image = image[None].transpose(0, 3, 1, 2)  # (1, H, W, C) -> (1, C, H, W)
        image = torch.from_numpy(image)
        
        # Load and preprocess mask
        mask = Image.open(mask_path).convert("L")
        mask = np.array(mask).astype(np.float32) / 255.0
        mask = mask[None, None]  # Add batch and channel dimensions
        
        # Binarize mask (threshold at 0.5)
        mask[mask < 0.5] = 0
        mask[mask >= 0.5] = 1
        mask = torch.from_numpy(mask)
        
        # Create masked image
        masked_image = (1 - mask) * image
        
        # Prepare batch
        batch = {
            "image": image,
            "mask": mask,
            "masked_image": masked_image
        }
        
        # Move to device and normalize to [-1, 1]
        for k in batch:
            batch[k] = batch[k].to(device=self.device)
            batch[k] = batch[k] * 2.0 - 1.0
        
        return batch
    
    def inpaint(
        self,
        image_path: str,
        mask_path: str,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Perform inpainting on a single image-mask pair.
        
        Args:
            image_path: Path to input image
            mask_path: Path to mask image
            output_path: Optional path to save result. If None, returns array only.
        
        Returns:
            Inpainted image as numpy array (H, W, C) in [0, 255] range
        """
        # Preprocess
        batch = self.preprocess_image_mask(image_path, mask_path)
        
        with torch.no_grad():
            with self.model.ema_scope():
                # Encode masked image
                c = self.model.cond_stage_model.encode(batch["masked_image"])
                
                # Concatenate downsampled mask
                cc = torch.nn.functional.interpolate(
                    batch["mask"],
                    size=c.shape[-2:]
                )
                c = torch.cat((c, cc), dim=1)
                
                # Sample from latent space
                shape = (c.shape[1] - 1,) + c.shape[2:]
                samples_ddim, _ = self.sampler.sample(
                    S=self.steps,
                    conditioning=c,
                    batch_size=c.shape[0],
                    shape=shape,
                    verbose=False,
                    eta=self.eta
                )
                
                # Decode from latent space
                x_samples_ddim = self.model.decode_first_stage(samples_ddim)
                
                # Denormalize
                image = torch.clamp((batch["image"] + 1.0) / 2.0, min=0.0, max=1.0)
                mask = torch.clamp((batch["mask"] + 1.0) / 2.0, min=0.0, max=1.0)
                predicted_image = torch.clamp(
                    (x_samples_ddim + 1.0) / 2.0,
                    min=0.0,
                    max=1.0
                )
                
                # Combine original and inpainted regions
                inpainted = (1 - mask) * image + mask * predicted_image
                inpainted = inpainted.cpu().numpy().transpose(0, 2, 3, 1)[0] * 255
                inpainted = inpainted.astype(np.uint8)
        
        # Save if output path provided
        if output_path:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
            Image.fromarray(inpainted).save(output_path)
            print(f"Saved result to: {output_path}")
        
        return inpainted
    
    def batch_inpaint(
        self,
        input_dir: str,
        output_dir: str,
        image_suffix: str = ".png",
        mask_suffix: str = "_mask.png"
    ):
        """
        Batch process multiple image-mask pairs from a directory.
        
        Args:
            input_dir: Directory containing image-mask pairs
            output_dir: Directory to save results
            image_suffix: Suffix for image files
            mask_suffix: Suffix for mask files (will replace image_suffix)
        """
        # Find all mask files
        mask_pattern = os.path.join(input_dir, f"*{mask_suffix}")
        masks = sorted(glob.glob(mask_pattern))
        
        # Find corresponding images
        images = []
        for mask in masks:
            image = mask.replace(mask_suffix, image_suffix)
            if os.path.exists(image):
                images.append(image)
            else:
                print(f"Warning: Image not found for mask {mask}")
        
        if len(images) == 0:
            raise ValueError(f"No image-mask pairs found in {input_dir}")
        
        print(f"Found {len(images)} image-mask pairs to process.")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process each pair
        for image_path, mask_path in tqdm(zip(images, masks), total=len(images)):
            output_filename = os.path.basename(image_path)
            output_path = os.path.join(output_dir, output_filename)
            
            try:
                self.inpaint(image_path, mask_path, output_path)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue


def main():
    parser = argparse.ArgumentParser(
        description="Standalone LDM Inpainting Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image-mask pair
  python standalone_inpaint.py --image img.png --mask mask.png --output out.png
  
  # Batch processing
  python standalone_inpaint.py --indir ./images/ --outdir ./outputs/
  
  # Custom model and steps
  python standalone_inpaint.py --image img.png --mask mask.png --output out.png \\
                                --ckpt custom_model.ckpt --steps 100
        """
    )
    
    # Input/output options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--image",
        type=str,
        help="Path to input image (for single image processing)"
    )
    input_group.add_argument(
        "--indir",
        type=str,
        help="Directory containing image-mask pairs (for batch processing)"
    )
    
    parser.add_argument(
        "--mask",
        type=str,
        help="Path to mask image (required for single image processing)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to output image (for single image processing)"
    )
    parser.add_argument(
        "--outdir",
        type=str,
        help="Directory to save outputs (for batch processing)"
    )
    
    # Model options
    parser.add_argument(
        "--config",
        type=str,
        default="models/ldm/inpainting_big/config.yaml",
        help="Path to model configuration file"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/ldm/inpainting_big/last.ckpt",
        help="Path to model checkpoint file"
    )
    
    # Sampling options
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of DDIM sampling steps (default: 50)"
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=0.0,
        help="DDIM eta parameter (0.0 for deterministic, default: 0.0)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.image and not args.mask:
        parser.error("--mask is required when using --image")
    if args.image and not args.output:
        parser.error("--output is required when using --image")
    if args.indir and not args.outdir:
        parser.error("--outdir is required when using --indir")
    
    # Initialize inpainter
    try:
        inpainter = LDMInpainter(
            config_path=args.config,
            ckpt_path=args.ckpt,
            device=args.device,
            steps=args.steps,
            eta=args.eta
        )
    except Exception as e:
        print(f"Error initializing model: {e}")
        sys.exit(1)
    
    # Process images
    try:
        if args.image:
            # Single image processing
            print(f"Processing: {args.image}")
            inpainter.inpaint(args.image, args.mask, args.output)
            print("Done!")
        else:
            # Batch processing
            inpainter.batch_inpaint(args.indir, args.outdir)
            print(f"Processed all images in {args.indir}")
    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
