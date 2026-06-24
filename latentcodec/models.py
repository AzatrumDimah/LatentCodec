import torch
import lpips
import pyiqa
from diffusers import AutoencoderKL, StableDiffusionPipeline, DDIMScheduler
from transformers import AutoImageProcessor, AutoModel


def load_sd15_vae(device=None):
    """
    Load Stable Diffusion 1.5 VAE.

    Returns
    -------
    vae : AutoencoderKL
    device : str
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    vae = AutoencoderKL.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        subfolder="vae",
        torch_dtype=dtype,
    )

    vae = vae.to(device)
    vae.eval()

    return vae, device


def load_sd15_diffusion(device=None, use_ddim=True):
    """
    Load Stable Diffusion 1.5 UNet and scheduler.

    Returns
    -------
    unet : UNet2DConditionModel
    scheduler : DDIMScheduler or default scheduler
    device : str
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    scheduler = (
        DDIMScheduler.from_config(pipe.scheduler.config)
        if use_ddim
        else pipe.scheduler
    )

    return pipe.unet, scheduler, device


def load_quality_models(device=None):
    """
    Load LPIPS and DINOv2 models for perceptual quality evaluation.

    Returns
    -------
    dict with keys: device, lpips, dino_processor, dino_model
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    lpips_model = lpips.LPIPS(net="alex").to(device)

    dino_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_model = AutoModel.from_pretrained("facebook/dinov2-base").to(device)
    dino_model.eval()

    return {
        "device": device,
        "lpips": lpips_model,
        "dino_processor": dino_processor,
        "dino_model": dino_model,
    }


def load_niqe_model():
    """
    Load NIQE blind quality metric model via pyiqa.

    Returns
    -------
    niqe_model : pyiqa metric
    """
    return pyiqa.create_metric("niqe")
