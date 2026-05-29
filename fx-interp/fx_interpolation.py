import os
import numpy as np
from tqdm import trange


class Scaler:
    def __init__(self, data: np.ndarray):
        self.scale_factor = float(np.max(np.abs(data)))
        if self.scale_factor <= 0:
            self.scale_factor = 1.0

    def scale(self, data: np.ndarray) -> np.ndarray:
        return data / self.scale_factor

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return data * self.scale_factor


def interpolate_complex_1d(values: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    """
    Interpolate complex values along one spatial axis using linear interpolation.
    """
    n = values.shape[0]
    x = np.arange(n, dtype=np.float32)
    out = values.copy()

    known_idx = np.where(known_mask)[0]
    if known_idx.size == 0:
        return np.zeros_like(values)
    if known_idx.size == 1:
        out[:] = values[known_idx[0]]
        return out

    re = np.interp(x, known_idx.astype(np.float32), values.real[known_idx])
    im = np.interp(x, known_idx.astype(np.float32), values.imag[known_idx])
    out = re + 1j * im
    return out


def fx_interpolate_patch(patch_trace_time: np.ndarray) -> np.ndarray:
    """
    F-X interpolation for one patch.

    patch_trace_time: shape (n_trace, n_time)
    Missing traces are assumed to be all zeros.
    """
    patch = np.asarray(patch_trace_time, dtype=np.float32)
    if patch.ndim != 2:
        raise ValueError(f"Expected 2D patch, got shape {patch.shape}")

    n_trace, n_time = patch.shape
    observed_mask = np.any(np.abs(patch) > 0, axis=1)

    # If there is no missing trace, return as-is.
    if np.all(observed_mask):
        return patch.copy()

    # FFT on time axis -> F-X domain
    spec = np.fft.rfft(patch, axis=1)  # (n_trace, n_freq)
    n_freq = spec.shape[1]

    spec_out = spec.copy()
    for k in range(n_freq):
        spec_out[:, k] = interpolate_complex_1d(spec[:, k], observed_mask)

    recon = np.fft.irfft(spec_out, n=n_time, axis=1).astype(np.float32)

    # Data consistency: keep observed traces exactly.
    recon[observed_mask] = patch[observed_mask]
    return recon


def main():
    x_path = "/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_x_test.npy"
    out_dir = "/home/jiyun/workspace/curvelet_synthetic/result_all/fx_interp"
    out_path = os.path.join(out_dir, "irregular_pred.npy")

    os.makedirs(out_dir, exist_ok=True)

    x_test = np.load(x_path).astype(np.float32)  # (N, 64, 256)
    if x_test.ndim != 3:
        raise ValueError(f"Expected x_test with shape (N,64,256), got {x_test.shape}")

    if np.any(~np.isfinite(x_test)):
        bad = int(np.sum(~np.isfinite(x_test)))
        print(f"[WARN] x_test has {bad} non-finite values. Replacing with 0.")
        x_test = np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = Scaler(x_test)
    x_test_scaled = scaler.scale(x_test)

    n_samples = x_test_scaled.shape[0]
    y_pred_scaled = np.zeros_like(x_test_scaled, dtype=np.float32)

    print(f"Loaded x_test: {x_test.shape}")
    print(f"Normalization scale_factor: {scaler.scale_factor:.6f}")
    for i in trange(n_samples, desc="F-X interpolation"):
        y_pred_scaled[i] = fx_interpolate_patch(x_test_scaled[i])

    # Final safety guard
    if np.any(~np.isfinite(y_pred_scaled)):
        bad = int(np.sum(~np.isfinite(y_pred_scaled)))
        print(f"[WARN] prediction has {bad} non-finite values. Replacing with 0.")
        y_pred_scaled = np.nan_to_num(y_pred_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    # Save inverse-scaled prediction (original amplitude scale)
    y_pred = scaler.inverse(y_pred_scaled).astype(np.float32)

    np.save(out_path, y_pred)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
