import numpy as np


def quantize(
    x: np.ndarray,
    bits: int,
    xmin: float = None,
    xmax: float = None,
):
    """
    Uniform quantization.

    Parameters
    ----------
    x : np.ndarray
        Floating-point array.
    bits : int
    xmin, xmax : float, optional
        Fixed quantization range. If omitted, computed from x.
        When provided, they are considered known to the receiver
        and are not counted in the transmitted size.

    Returns
    -------
    q : np.ndarray
        Integer array (uint8 / uint16 / uint32 depending on bits).
    metadata : dict
        Everything needed to dequantize, plus size estimates.
    """
    levels = 2 ** bits
    fixed_range = xmin is not None and xmax is not None

    if not fixed_range:
        xmin, xmax = float(np.min(x)), float(np.max(x))

    q = np.round((x - xmin) * (levels - 1) / (xmax - xmin + 1e-12))

    if bits <= 8:
        dtype = np.uint8
    elif bits <= 16:
        dtype = np.uint16
    else:
        dtype = np.uint32

    q = q.astype(dtype)

    # bits: 1B (uint8), xmin/xmax: 4B each (float32) — only paid when computed from data
    metadata_bytes = 0 if fixed_range else 9

    metadata = {
        "bits": bits,
        "xmin": float(xmin),
        "xmax": float(xmax),
        "array_bytes": int(q.nbytes),
        "metadata_bytes": metadata_bytes,
        "total_bytes": int(q.nbytes) + metadata_bytes,
    }

    return q, metadata


def dequantize(q: np.ndarray, metadata: dict) -> np.ndarray:
    """
    Uniform dequantization.

    Parameters
    ----------
    q : np.ndarray
        Integer array produced by quantize().
    metadata : dict
        Must contain bits, xmin, xmax.

    Returns
    -------
    x_hat : np.ndarray
        Reconstructed float32 array.
    """
    bits = metadata["bits"]
    xmin, xmax = metadata["xmin"], metadata["xmax"]
    levels = 2 ** bits

    return q.astype(np.float32) * (xmax - xmin) / (levels - 1 + 1e-12) + xmin
