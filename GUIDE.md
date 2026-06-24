# API Guide

---

## Models

All pretrained model loading lives in `models.py`. Load once, pass everywhere.

---

### `load_sd15_vae`

```python
vae, device = load_sd15_vae(device=None)
```

Loads the VAE from `runwayml/stable-diffusion-v1-5`. Uses `float16` on CUDA, `float32` on CPU.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `device` | `str` | `None` | `"cuda"` or `"cpu"`. Auto-detected if omitted. |

**Returns** `(vae, device)` — `AutoencoderKL`, `str`

```python
vae, device = load_sd15_vae()
vae, device = load_sd15_vae(device="cpu")
```

---

### `load_sd15_diffusion`

```python
unet, scheduler, device = load_sd15_diffusion(device=None, use_ddim=True)
```

Loads the UNet and scheduler from `runwayml/stable-diffusion-v1-5`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `device` | `str` | `None` | Auto-detected if omitted. |
| `use_ddim` | `bool` | `True` | Use `DDIMScheduler`. If `False`, uses the pipeline default (PNDM). |

**Returns** `(unet, scheduler, device)`

```python
unet, scheduler, device = load_sd15_diffusion()
unet, scheduler, device = load_sd15_diffusion(device="cuda", use_ddim=False)
```

---

### `load_quality_models`

```python
models = load_quality_models(device=None)
```

Loads LPIPS (AlexNet) and DINOv2-base for perceptual quality scoring.

**Returns** `dict` with keys: `device`, `lpips`, `dino_processor`, `dino_model`

```python
models = load_quality_models()
models = load_quality_models(device="cpu")
```

---

### `load_niqe_model`

```python
niqe_model = load_niqe_model()
```

Loads the NIQE blind quality metric via `pyiqa`. No arguments.

```python
niqe_model = load_niqe_model()
```

---

## Codec

Encode images to SD1.5 latent space and decode them back.

---

### `encode_image`

```python
latents = encode_image(image, vae, size=512)
```

Encodes an RGB image into latent space. Handles resizing internally: the image is scaled to fit within `size × size` preserving aspect ratio, centered, and padded with black. Padding uses `-1` (black in `[-1, 1]` space).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `image` | `np.ndarray` or `PIL.Image` | — | RGB, shape `[H, W, 3]`. uint8 or float `[0, 1]`. |
| `vae` | `AutoencoderKL` | — | From `load_sd15_vae()`. |
| `size` | `int` | `512` | Target square size. Must be a positive multiple of 8. |

**Returns** `torch.Tensor` — shape `[1, 4, size/8, size/8]`

**Raises**
- `TypeError` — if `image` is not a numpy array or PIL Image, or has wrong dtype
- `ValueError` — if `image` is not 3D, not 3 channels, or `size` is not a multiple of 8

```python
import numpy as np
from PIL import Image

image = np.array(Image.open("photo.jpg").convert("RGB"))
latents = encode_image(image, vae)              # 512×512 default
latents = encode_image(image, vae, size=256)    # smaller latents
```

---

### `decode_latents`

```python
image_tensor = decode_latents(latents, vae)
```

Decodes a latent tensor back to an image tensor.

| Parameter | Type | Description |
|---|---|---|
| `latents` | `torch.Tensor` | Shape `[B, 4, H, W]` |
| `vae` | `AutoencoderKL` | From `load_sd15_vae()`. |

**Returns** `torch.Tensor` — shape `[B, 3, H×8, W×8]`, range `[0, 1]`

```python
image_tensor = decode_latents(latents, vae)   # [1, 3, 512, 512]

# Convert to numpy uint8
import numpy as np
img = (image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
```

---

## Quantization

Pure NumPy. No PyTorch. No compression. Float array in, integer array + metadata out.

---

### `quantize`

```python
q, metadata = quantize(x, bits, xmin=None, xmax=None)
```

Uniform quantization of a float array.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `x` | `np.ndarray` | — | Any shape float array. |
| `bits` | `int` | — | Bit depth. `1–8` → uint8, `9–16` → uint16, `17+` → uint32. |
| `xmin` | `float` | `None` | Fixed range minimum. Computed from `x` if omitted. |
| `xmax` | `float` | `None` | Fixed range maximum. Computed from `x` if omitted. |

**Returns** `(q, metadata)`

- `q` — integer array
- `metadata` — dict with keys:
  - `bits`, `xmin`, `xmax`
  - `array_bytes` — exact byte size of `q`
  - `metadata_bytes` — `9` if range was computed (must be transmitted), `0` if range was supplied (already known to receiver)
  - `total_bytes` — `array_bytes + metadata_bytes`

```python
# Range computed from data
q, meta = quantize(latent_np, bits=4)
print(meta["total_bytes"])   # q.nbytes + 9

# Fixed range — metadata overhead is 0
q, meta = quantize(latent_np, bits=4, xmin=-4.0, xmax=4.0)
print(meta["total_bytes"])   # q.nbytes only

# Compression ratio vs original float32
ratio = latent_np.nbytes / meta["total_bytes"]
```

---

### `dequantize`

```python
x_hat = dequantize(q, metadata)
```

Reconstructs a float array from a quantized integer array.

| Parameter | Type | Description |
|---|---|---|
| `q` | `np.ndarray` | Integer array from `quantize()`. |
| `metadata` | `dict` | Must contain `bits`, `xmin`, `xmax`. |

**Returns** `np.ndarray` — float32, same shape as original `x`

```python
x_hat = dequantize(q, meta)   # float32, same shape as latent_np
```

---

## Diffusion

Model-agnostic functions. Accept any `unet` and `scheduler` — not tied to SD1.5.

---

### `predict_noise`

```python
noise = predict_noise(latent, timestep, unet)
```

Raw UNet forward pass. Returns the predicted noise tensor at a given timestep.

```python
t = torch.tensor([20], device=device)
noise = predict_noise(latents, t, unet)   # same shape as latents
```

---

### `latent_velocity`

```python
velocity = latent_velocity(latent, timestep, unet)
```

Direction the latent should move to become cleaner. Negation of the noise prediction.

```python
v = latent_velocity(latents, t, unet)
```

---

### `reverse_step`

```python
latent_new = reverse_step(latent, timestep, unet, scheduler)
```

One denoising step: predict noise, let the scheduler update the latent.

```python
t = torch.tensor([20], device=device)
latent_denoised = reverse_step(latents, t, unet, scheduler)
```

---

### `reverse_diffuse`

```python
result = reverse_diffuse(latent, start_timestep, num_steps, unet, scheduler)
```

Chains multiple reverse steps starting from `start_timestep`.

| Parameter | Type | Description |
|---|---|---|
| `latent` | `torch.Tensor` | Starting latent. |
| `start_timestep` | `int` | Timestep to begin denoising from. |
| `num_steps` | `int` | Number of denoising steps to run. |

```python
result = reverse_diffuse(latents, start_timestep=50, num_steps=10, unet=unet, scheduler=scheduler)
```

---

### `movement_norm`

```python
delta = movement_norm(latent, timestep, unet, scheduler)
```

Scalar. How far the latent moves after one reverse step at timestep `t`. Near zero means the latent is approximately stationary (fixed-point) at that noise level.

```python
t = torch.tensor([5], device=device)
delta = movement_norm(latents, t, unet, scheduler)   # float
```

---

### `velocity_norm`

```python
mag = velocity_norm(latent, timestep, unet)
```

Scalar. Magnitude of the UNet's predicted direction of change. Cheaper than `movement_norm` — no scheduler step involved.

```python
mag = velocity_norm(latents, t, unet)   # float
```

---

### `timestep_sweep`

```python
results = timestep_sweep(latent, timesteps, unet, scheduler)
```

Runs `movement_norm` and `velocity_norm` across a list of timesteps.

**Returns** `list[dict]` — one dict per timestep with keys `timestep`, `movement`, `velocity`

```python
results = timestep_sweep(
    latents,
    timesteps=[1, 5, 10, 20, 50, 100],
    unet=unet,
    scheduler=scheduler,
)

for r in results:
    print(r["timestep"], r["movement"], r["velocity"])
```

---

## Metrics

All metric functions accept `np.ndarray` images, shape `[H, W, 3]`, uint8 or float `[0, 1]`.

---

### `to_float_image`

```python
img_f = to_float_image(img)
```

Normalizes a uint8 or float image to float32 `[0, 1]`. Used internally by all metric functions — call it yourself if you need a consistent representation.

```python
img_f = to_float_image(img)   # float32, [0, 1]
```

---

### `reference_metrics`

```python
scores = reference_metrics(reference, test)
```

Classical full-reference metrics. Both inputs must be the same shape.

**Returns** `dict` with keys `MSE`, `PSNR`, `SSIM`

```python
scores = reference_metrics(original, reconstructed)
# {"MSE": 0.0012, "PSNR": 34.2, "SSIM": 0.91}
```

---

### `lpips_score`

```python
score = lpips_score(img1, img2, models)
```

Learned Perceptual Image Patch Similarity using AlexNet. Lower is better.

| Parameter | Type | Description |
|---|---|---|
| `img1`, `img2` | `np.ndarray` | RGB images, same shape. |
| `models` | `dict` | From `load_quality_models()`. |

```python
score = lpips_score(original, reconstructed, models)   # float, lower = more similar
```

---

### `dino_similarity`

```python
sim = dino_similarity(img1, img2, models)
```

Cosine similarity between DINOv2-base CLS token embeddings. Measures semantic / structural preservation. Higher is better, range roughly `[-1, 1]`.

```python
sim = dino_similarity(original, reconstructed, models)   # float, higher = more similar
```

---

### `brisque_score`

```python
score = brisque_score(image)
```

Blind/Referenceless Image Spatial Quality Evaluator. No reference image needed. Lower is better (0 = pristine, 100 = heavily distorted).

```python
score = brisque_score(reconstructed)   # float
```

---

### `niqe_score`

```python
score = niqe_score(image, niqe_model)
```

Natural Image Quality Evaluator. No reference image needed. Lower is better.

```python
niqe_model = load_niqe_model()
score = niqe_score(reconstructed, niqe_model)   # float
```

---

### `evaluate_images`

```python
df = evaluate_images(reference, test_images, models, niqe_model)
```

Runs all metrics against a reference image for a dict of named test images. Returns a pandas DataFrame.

| Parameter | Type | Description |
|---|---|---|
| `reference` | `np.ndarray` | Ground truth image. |
| `test_images` | `dict[str, np.ndarray]` | Named images to compare. |
| `models` | `dict` | From `load_quality_models()`. |
| `niqe_model` | — | From `load_niqe_model()`. |

**Returns** `pd.DataFrame` — columns: `Name`, `MSE`, `PSNR`, `SSIM`, `LPIPS`, `DINO_SIM`, `BRISQUE`, `NIQE`, `BRISQUE_DELTA`, `NIQE_DELTA`

`*_DELTA` columns are relative to the reference image's own blind scores, so you can see whether the reconstruction is better or worse than the original from the blind metric's perspective.

```python
models     = load_quality_models()
niqe_model = load_niqe_model()

df = evaluate_images(
    reference=original,
    test_images={
        "8bit": img_8bit,
        "4bit": img_4bit,
        "2bit": img_2bit,
    },
    models=models,
    niqe_model=niqe_model,
)

print(df.to_string(index=False))
```
