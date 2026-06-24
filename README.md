# LatentCodec

A research toolkit for experimenting with image compression in the latent space of Stable Diffusion 1.5.

The core idea: encode an image into SD1.5 latents, apply lossy quantization, measure how far the corrupted latent has drifted from the clean data manifold using the pretrained diffusion dynamics, and evaluate perceptual quality of the reconstruction.

## Modules

| Module | What it does |
|---|---|
| `models.py` | Load pretrained models (VAE, UNet, LPIPS, DINOv2, NIQE) |
| `codec.py` | Encode images to latents and decode latents back to images |
| `quantize.py` | Uniform quantization and dequantization of float arrays |
| `diffusion.py` | Noise prediction, denoising steps, and stationarity measurement |
| `metrics.py` | Perceptual and blind quality metrics |

## Install

```bash
pip install -e .
```

## Quick Example

```python
import numpy as np
from PIL import Image
from latentcodec import (
    load_sd15_vae, load_sd15_diffusion, load_quality_models, load_niqe_model,
    encode_image, decode_latents,
    quantize, dequantize,
    timestep_sweep, evaluate_images,
)

# Load models once
vae, device         = load_sd15_vae()
unet, scheduler, _  = load_sd15_diffusion(device=device)
models              = load_quality_models(device=device)
niqe_model          = load_niqe_model()

# Encode
image = np.array(Image.open("photo.jpg").convert("RGB"))
latents = encode_image(image, vae)           # [1, 4, 64, 64] torch tensor

# Quantize
latent_np = latents.cpu().numpy()
q, meta = quantize(latent_np, bits=4)
latent_hat = dequantize(q, meta)

# Measure stationarity of the quantized latent
import torch
latent_hat_t = torch.from_numpy(latent_hat).to(device)
sweep = timestep_sweep(latent_hat_t, [1, 5, 10, 20, 50, 100], unet, scheduler)

# Decode and evaluate
reconstructed_tensor = decode_latents(latent_hat_t, vae)  # [1, 3, 512, 512]
reconstructed = (reconstructed_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

df = evaluate_images(image, {"4bit": reconstructed}, models, niqe_model)
print(df)
```

## Dependencies

- `torch`, `diffusers`, `transformers`, `accelerate` — SD1.5 backbone
- `lpips`, `pyiqa` — perceptual and blind quality metrics
- `scikit-image` — PSNR / SSIM
- `image-quality` — BRISQUE
- `numpy`, `pillow`, `pandas`
