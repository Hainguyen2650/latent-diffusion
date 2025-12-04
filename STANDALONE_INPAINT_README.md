# Standalone LDM Inpainting Script

A standalone Python script for performing image inpainting using Latent Diffusion Models (LDM).

## Features

- **Single Image Processing**: Process individual image-mask pairs
- **Batch Processing**: Process multiple image-mask pairs from a directory
- **Flexible Configuration**: Customizable model paths, sampling steps, and device selection
- **Self-Contained**: Minimal dependencies on project structure

## Installation

Ensure you have the required dependencies:

```bash
pip install torch torchvision
pip install pillow numpy omegaconf tqdm
```

## Usage

### Single Image-Mask Pair

Process a single image with its corresponding mask:

```bash
python standalone_inpaint.py \
    --image path/to/image.png \
    --mask path/to/mask.png \
    --output path/to/output.png
```

### Batch Processing

Process all image-mask pairs in a directory. The script expects pairs where mask files have `_mask.png` suffix:

```bash
python standalone_inpaint.py \
    --indir path/to/images/ \
    --outdir path/to/outputs/
```

For example, if you have:
- `image1.png` and `image1_mask.png`
- `image2.png` and `image2_mask.png`

The script will automatically pair them and save results to the output directory.

### Advanced Options

```bash
python standalone_inpaint.py \
    --image img.png \
    --mask mask.png \
    --output out.png \
    --config models/ldm/inpainting_big/config.yaml \
    --ckpt models/ldm/inpainting_big/last.ckpt \
    --steps 100 \
    --eta 0.0 \
    --device cuda
```

**Parameters:**
- `--config`: Path to model configuration YAML file (default: `models/ldm/inpainting_big/config.yaml`)
- `--ckpt`: Path to model checkpoint file (default: `models/ldm/inpainting_big/last.ckpt`)
- `--steps`: Number of DDIM sampling steps (default: 50, more steps = higher quality but slower)
- `--eta`: DDIM eta parameter (default: 0.0 for deterministic sampling)
- `--device`: Device to use (`cuda` or `cpu`, default: auto-detect)

## Mask Format

- **White pixels** (value > 128): Regions to be inpainted
- **Black pixels** (value < 128): Regions to be preserved

The mask should be a grayscale image with the same dimensions as the input image.

## Code Structure

The script provides a `LDMInpainter` class that can be imported and used programmatically:

```python
from standalone_inpaint import LDMInpainter

# Initialize
inpainter = LDMInpainter(
    config_path="models/ldm/inpainting_big/config.yaml",
    ckpt_path="models/ldm/inpainting_big/last.ckpt",
    steps=50
)

# Process single image
result = inpainter.inpaint("image.png", "mask.png", "output.png")

# Or process batch
inpainter.batch_inpaint("input_dir/", "output_dir/")
```

## Requirements

- Python 3.7+
- PyTorch
- PIL/Pillow
- NumPy
- OmegaConf
- tqdm

## Notes

- The script automatically detects CUDA availability and uses GPU if available
- Model checkpoint should contain a `state_dict` key or be a direct state dictionary
- Input images are automatically normalized and resized as needed by the model
- The script preserves the original image in non-masked regions and only modifies masked areas
