import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from imquality import brisque as brisque_lib


def to_float_image(img: np.ndarray) -> np.ndarray:
    """H x W x C numpy array, uint8 or float, normalized to [0, 1] float32."""
    img = img.astype(np.float32)
    if img.max() > 1:
        img = img / 255.0
    return img


def _to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray((to_float_image(img) * 255).astype(np.uint8))


def _to_tensor_01(img: np.ndarray) -> torch.Tensor:
    return transforms.ToTensor()(_to_pil(img))


@torch.no_grad()
def dino_similarity(img1: np.ndarray, img2: np.ndarray, models: dict) -> float:
    processor = models["dino_processor"]
    model     = models["dino_model"]
    device    = models["device"]

    def embed(img):
        inp = {k: v.to(device) for k, v in processor(images=_to_pil(img), return_tensors="pt").items()}
        return model(**inp).last_hidden_state.mean(1)

    return float(F.cosine_similarity(embed(img1), embed(img2)).item())


@torch.no_grad()
def lpips_score(img1: np.ndarray, img2: np.ndarray, models: dict) -> float:
    device = models["device"]

    def prep(img):
        return (_to_tensor_01(img) * 2 - 1).unsqueeze(0).to(device)

    return float(models["lpips"](prep(img1), prep(img2)).item())


def reference_metrics(reference: np.ndarray, test: np.ndarray) -> dict:
    ref = to_float_image(reference)
    tst = to_float_image(test)
    return {
        "MSE":  float(np.mean((ref - tst) ** 2)),
        "PSNR": float(peak_signal_noise_ratio(ref, tst, data_range=1.0)),
        "SSIM": float(structural_similarity(ref, tst, channel_axis=-1, data_range=1.0)),
    }


def brisque_score(image: np.ndarray) -> float:
    return float(brisque_lib.score(_to_pil(image)))


def niqe_score(image: np.ndarray, niqe_model) -> float:
    x = _to_tensor_01(image).unsqueeze(0)
    return float(niqe_model(x).detach().cpu().item())


def evaluate_images(
    reference: np.ndarray,
    test_images: dict,
    models: dict,
    niqe_model,
) -> "pd.DataFrame":
    """
    Parameters
    ----------
    reference : np.ndarray
        H x W x C reference image.
    test_images : dict[str, np.ndarray]
        Named test images to evaluate against the reference.
    models : dict
        Output of load_quality_models().
    niqe_model
        Output of load_niqe_model().

    Returns
    -------
    pd.DataFrame
        One row per test image with columns:
        Name, MSE, PSNR, SSIM, LPIPS, DINO_SIM,
        BRISQUE, NIQE, BRISQUE_DELTA, NIQE_DELTA
    """
    ref_brisque = brisque_score(reference)
    ref_niqe    = niqe_score(reference, niqe_model)

    rows = []
    for name, image in test_images.items():
        row = {"Name": name}
        row.update(reference_metrics(reference, image))
        row["LPIPS"]         = lpips_score(reference, image, models)
        row["DINO_SIM"]      = dino_similarity(reference, image, models)
        row["BRISQUE"]       = brisque_score(image)
        row["NIQE"]          = niqe_score(image, niqe_model)
        row["BRISQUE_DELTA"] = row["BRISQUE"] - ref_brisque
        row["NIQE_DELTA"]    = row["NIQE"]    - ref_niqe
        rows.append(row)

    return pd.DataFrame(rows)
