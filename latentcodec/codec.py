import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL


def _to_tensor(image: "np.ndarray | Image.Image") -> torch.Tensor:
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))

    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"image must be a numpy array or PIL Image, got {type(image).__name__}"
        )
    if image.ndim != 3:
        raise ValueError(
            f"image must be 3-dimensional [H, W, C], got shape {image.shape}"
        )
    if image.shape[2] != 3:
        raise ValueError(
            f"image must have 3 channels (RGB), got {image.shape[2]} channels"
        )
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif not np.issubdtype(image.dtype, np.floating):
        raise TypeError(
            f"image dtype must be uint8 or float, got {image.dtype}"
        )

    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()  # [1, 3, H, W] in [0, 1]
    return tensor * 2 - 1  # [-1, 1]


def _letterbox(tensor: torch.Tensor, size: int) -> torch.Tensor:
    _, _, h, w = tensor.shape
    scale = min(size / h, size / w)
    new_h = max(8, round(h * scale) // 8 * 8)
    new_w = max(8, round(w * scale) // 8 * 8)

    resized = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False)

    pad_h = size - new_h
    pad_w = size - new_w
    top, left = pad_h // 2, pad_w // 2

    return F.pad(resized, (left, pad_w - left, top, pad_h - top), value=-1.0)


@torch.no_grad()
def encode_image(
    image,
    vae: AutoencoderKL,
    size: int = 512,
) -> torch.Tensor:
    """
    Encode an image into latent space.

    Parameters
    ----------
    image : np.ndarray or PIL.Image.Image
        RGB image, shape [H, W, 3]. uint8 or float in [0, 1].
    vae : AutoencoderKL
    size : int
        Target square size before encoding (must be a positive multiple of 8).
        Image is resized preserving aspect ratio and padded with black. Default 512.

    Returns
    -------
    latents : torch.Tensor
        Shape: [1, 4, size/8, size/8]
    """
    if size <= 0 or size % 8 != 0:
        raise ValueError(f"size must be a positive multiple of 8, got {size}")

    device = next(vae.parameters()).device
    dtype = next(vae.parameters()).dtype

    tensor = _to_tensor(image)
    tensor = _letterbox(tensor, size).to(device=device, dtype=dtype)

    return vae.encode(tensor).latent_dist.mean


@torch.no_grad()
def decode_latents(latents: torch.Tensor, vae: AutoencoderKL) -> torch.Tensor:
    """
    Decode latent tensor back to image.

    Parameters
    ----------
    latents : torch.Tensor
        Shape: [B, 4, H, W]
    vae : AutoencoderKL

    Returns
    -------
    image : torch.Tensor
        Shape: [B, 3, H*8, W*8], range [0, 1]
    """
    image = vae.decode(latents).sample
    return (image / 2 + 0.5).clamp(0, 1)
