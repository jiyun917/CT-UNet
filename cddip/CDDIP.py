import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

# guided_diffusion 패키지가 있는 루트를 sys.path에 추가
SHARED_SYNTH_ROOT = "/home/jiyun/workspace/curvelet_synthetic"
if SHARED_SYNTH_ROOT not in sys.path:
    sys.path.insert(0, SHARED_SYNTH_ROOT)

# ===== CDDIP imports (DiffDIP.py 스타일) =====
from guided_diffusion.script_util import create_model
from guided_diffusion.NetworkPaul import AttU_Net
from ddpm import Diffusion


# -----------------------------
# 0) 유틸: 마스크 / 저장 / 지표
# -----------------------------
def make_regular_mask_time_trace(H_time: int, W_trace: int, keep_every=5, keep_offset=4, device="cuda"):
    """
    mask shape: [1,3,H_time,W_trace]
    관측=1, 결측=0
    - 너 TF: patch_removed[0::5]=0,1::5=0,2::5=0,3::5=0
      => trace index에서 (idx % 5 == 4)만 관측
    """
    mask = torch.zeros((1, 3, H_time, W_trace), dtype=torch.float32, device=device)
    keep_cols = np.arange(W_trace)[keep_offset::keep_every]
    mask[:, :, :, keep_cols] = 1.0
    return mask


def make_mask_from_measurement(tile_time_trace: np.ndarray, device="cuda") -> torch.Tensor:
    """
    Measurement 기반 마스크 생성.
    tile_time_trace: (H=time, W=trace)
    trace 방향(W)에서 완전히 0인 컬럼을 결측으로 간주.
    반환 shape: [1,3,H,W]
    """
    if tile_time_trace.ndim != 2:
        raise ValueError(f"Expected 2D tile, got {tile_time_trace.shape}")
    trace_present = np.any(tile_time_trace != 0, axis=0)  # (W,)
    mask = np.zeros_like(tile_time_trace, dtype=np.float32)
    mask[:, trace_present] = 1.0
    mask = torch.from_numpy(mask)[None, None, :, :].float().repeat(1, 3, 1, 1).to(device)
    return mask


def normalize_for_display(img2d: np.ndarray, p_lo=1, p_hi=99, lo=None, hi=None) -> np.ndarray:
    """
    seismic처럼 진폭 범위가 넓을 수 있어, 퍼센타일로 display 정규화 후 uint8 반환
    """
    x = img2d.astype(np.float32)
    if lo is None or hi is None:
        lo, hi = np.percentile(x, [p_lo, p_hi])
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    x = (x - lo) / (hi - lo)
    x = np.clip(x, 0, 1)
    return (x * 255).astype(np.uint8)


def normalize_to_minus1_1(x: np.ndarray, scale_factor: float) -> np.ndarray:
    """
    Scale data to [-1, 1] using a shared scale factor.
    """
    if scale_factor <= 0:
        raise ValueError(f"Invalid scale_factor: {scale_factor}")
    x = x.astype(np.float32) / scale_factor
    return np.clip(x, -1.0, 1.0)


def save_quad_png(inp, gt, recon, resid, out_path):
    # Use GT-based scaling for consistent comparison across panels
    gt_lo, gt_hi = np.percentile(gt.astype(np.float32), [1, 99])
    inp_u8 = normalize_for_display(inp, lo=gt_lo, hi=gt_hi)
    gt_u8 = normalize_for_display(gt, lo=gt_lo, hi=gt_hi)
    rc_u8 = normalize_for_display(recon, lo=gt_lo, hi=gt_hi)

    # Residual shown as absolute magnitude with its own range
    resid_abs = np.abs(resid)
    rs_u8 = normalize_for_display(resid_abs, p_lo=1, p_hi=99)
    cat = np.concatenate([inp_u8, gt_u8, rc_u8, rs_u8], axis=1)  # (H, 4W)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.imshow(cat, aspect="auto", cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()



def psnr(a, b, data_range=2.0):
    """
    a,b: np.ndarray
    data_range: 입력 범위가 대략 [-1,1]이면 2.0
    """
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 20 * np.log10(data_range) - 10 * np.log10(mse)


def build_timestep_schedule(noise_steps, iter_num, schedule="linear"):
    """
    Build a monotonic decreasing timestep schedule in [1, noise_steps-1].
    Supports linear/quadratic/exponential spacing as described in the paper.
    """
    if iter_num < 2:
        return [noise_steps - 1, 1]

    max_t = noise_steps - 1
    min_t = 1
    s = np.linspace(0.0, 1.0, iter_num, dtype=np.float32)
    if schedule == "quadratic":
        s = s ** 2
    elif schedule == "exponential":
        s = (np.exp(s) - 1.0) / (np.e - 1.0)

    ts = max_t - (max_t - min_t) * s
    ts = np.round(ts).astype(np.int64)
    ts = np.clip(ts, min_t, max_t)
    ts = np.unique(ts)[::-1].tolist()

    if ts[0] != max_t:
        ts = [max_t] + ts
    if ts[-1] != min_t:
        ts.append(min_t)
    return ts


def dip_steps_schedule(step_idx, base_steps=50, drop=10, every=5, min_steps=10):
    """
    Paper setting: start with 50 DIP steps and decrease by 10 every 5 timesteps.
    """
    decrements = step_idx // every
    return max(min_steps, base_steps - drop * decrements)


# -----------------------------
# 1) DIP 최적화 (64x256도 되게 일반화)
# -----------------------------
def trainDPI_general(
    model_dip,
    mask,
    y,
    device,
    epochs=4,
    input_x=None,
    lr=1e-3,
    early_stop=True,
    patience=15,
    min_delta=1e-7,
):
    """
    model_dip: AttU_Net
    mask, y: torch tensor shape [1,3,H,W]
    """
    model_dip = model_dip.to(device).train()
    opt = torch.optim.AdamW(model_dip.parameters(), lr=lr)

    # DIP 입력(noise): input_x를 주면 그걸 초기로 사용
    if input_x is None:
        noise = torch.rand_like(y, device=device)
    else:
        noise = input_x.detach().to(device, dtype=torch.float32)

    loss_hist = []
    best = float("inf")
    bad = 0
    for _ in range(epochs):
        out = model_dip(noise)
        loss = F.mse_loss(mask * out, y)  # 관측 위치만 맞춤
        loss.backward()
        opt.step()
        opt.zero_grad()
        cur = float(loss.item())
        loss_hist.append(cur)
        if early_stop:
            if cur < best - min_delta:
                best = cur
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

    model_dip.eval()
    with torch.no_grad():
        out = model_dip(noise)

    return out.clamp(-1, 1), loss_hist


# -----------------------------
# 2) CDDIP 한 장 복원
# -----------------------------
def cddip_reconstruct_one(patch_trace_time: np.ndarray,
                         device: str,
                         ckpt_path: str,
                         iter_num=25,
                         dip_epochs=50,
                         noise_steps=1000,
                         timestep_schedule="linear",
                         tile_size=128,
                         overlap=32,
                         mask_from_measurement=True):
    """
    patch_trace_time: (64,256) = (trace, time)
    return: (64,256)
    """

    # ===== 축 맞추기 =====
    # DiffDIP 예제는 마지막 축(indx)이 trace로 동작하도록 짜여있음
    # 너 데이터는 (trace,time)이라서 (time,trace)로 바꿔 넣고 다시 되돌림
    patch_time_trace = patch_trace_time.T  # (256,64)
    H, W = patch_time_trace.shape  # H=time, W=trace

    # diffusion model load (pretrained)
    # NOTE: create_model(image_size=128, ...) is kept for ckpt compatibility.
    diff_model = create_model(image_size=128, num_channels=64, num_res_blocks=3).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    diff_model.load_state_dict(ckpt)
    diff_model.eval()

    diffusion = Diffusion(noise_steps=noise_steps, img_size=128, device=device)
    alpha_hat = diffusion.alpha_hat

    # timestep schedule (Algorithm 1: starts at T-1, ends at 1)
    seq = build_timestep_schedule(noise_steps, iter_num, schedule=timestep_schedule)

    def reconstruct_tile(tile_np: np.ndarray, valid_h: int, valid_w: int) -> np.ndarray:
        # tile_np: (tile_size, tile_size) time x trace
        # 1ch -> 3ch 복제 (CDDIP 모델이 in_channels=3)
        img = torch.from_numpy(tile_np)[None, None, :, :].float().repeat(1, 3, 1, 1).to(device)

        # measurement 기반 마스크 또는 정규 샘플링 마스크
        if mask_from_measurement:
            mask = make_mask_from_measurement(tile_np, device=device)
        else:
            mask = make_regular_mask_time_trace(tile_size, tile_size, keep_every=5, keep_offset=4, device=device)
        if valid_h < tile_size:
            mask[:, :, valid_h:, :] = 0.0
        if valid_w < tile_size:
            mask[:, :, :, valid_w:] = 0.0

        # measurement
        y = img * mask

        # DIP model (warm-start within the tile)
        dip = AttU_Net(img_ch=3, output_ch=3).to(device)

        # init x
        x = torch.randn_like(img, device=device)

        for i in trange(len(seq), desc="CDDIP", leave=False):
            t = seq[i]

            # diffusion step with reusable noise
            if t > 1:
                z = torch.randn_like(x)
            else:
                z = torch.zeros_like(x)
            x_hat, _ = diffusion.resample_single_with_noise(diff_model, t, x, noise=z)

            # DIP refinement (budget 반영)
            # Keep the highest DIP steps longer before decaying
            step_epochs = dip_steps_schedule(i, base_steps=dip_epochs, drop=10, every=11, min_steps=10)
            x, cost = trainDPI_general(dip, mask, y, device, epochs=step_epochs, input_x=x_hat.clamp(-1, 1))

            # 다음 단계로 noise 주입
            if t > 1 and i + 1 < len(seq):
                t_next = seq[i + 1]
                x = torch.sqrt(alpha_hat[t_next]) * x + torch.sqrt(1 - alpha_hat[t_next]) * z

        return x[0, 0].detach().cpu().numpy()

    # ===== 타일링으로 128x128 모델 입력 유지 (Overlap + Blend) =====
    stride = max(1, tile_size - overlap)
    pad_h = (stride - (H % stride)) % stride
    pad_w = (stride - (W % stride)) % stride
    if H + pad_h < tile_size:
        pad_h += (tile_size - (H + pad_h))
    if W + pad_w < tile_size:
        pad_w += (tile_size - (W + pad_w))
    padded = np.pad(patch_time_trace, ((0, pad_h), (0, pad_w)), mode="reflect")
    Hp, Wp = padded.shape

    win = np.outer(np.hanning(tile_size), np.hanning(tile_size)).astype(np.float32)
    win = np.maximum(win, 1e-3)

    out_padded = np.zeros_like(padded, dtype=np.float32)
    weight = np.zeros_like(padded, dtype=np.float32)
    hs_list = list(range(0, Hp - tile_size + 1, stride))
    ws_list = list(range(0, Wp - tile_size + 1, stride))
    if not hs_list or hs_list[-1] != Hp - tile_size:
        hs_list.append(Hp - tile_size)
    if not ws_list or ws_list[-1] != Wp - tile_size:
        ws_list.append(Wp - tile_size)
    for hs in hs_list:
        for ws in ws_list:
            tile = padded[hs:hs + tile_size, ws:ws + tile_size]
            valid_h = min(tile_size, H - hs)
            valid_w = min(tile_size, W - ws)
            recon_tile = reconstruct_tile(tile, valid_h=valid_h, valid_w=valid_w)
            out_padded[hs:hs + tile_size, ws:ws + tile_size] += recon_tile * win
            weight[hs:hs + tile_size, ws:ws + tile_size] += win

    weight = np.maximum(weight, 1e-6)
    out_padded = out_padded / weight

    out_time_trace = out_padded[:H, :W]
    out_trace_time = out_time_trace.T                # (trace,time)로 복귀
    return out_trace_time


# -----------------------------
# 3) 메인: 복원 + 이미지 저장
# -----------------------------
def main():
    # ===== 입출력 경로 =====
    x_path = "/home/jiyun/workspace/curvelet_synthetic/result_all/data/x_test_inv_67.npy"
    y_path = "/home/jiyun/workspace/curvelet_synthetic/result_all/data/y_test_inv_67.npy"

    out_dir = "/home/jiyun/workspace/curvelet_synthetic/cddip"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "triplets"), exist_ok=True)

    # ===== CDDIP pretrained ckpt 경로 =====
    # download_models.txt/README 안내대로 ckpt를 받아서 이 위치에 두면 됨
    ckpt_candidates = [
        "/home/jiyun/workspace/curvelet_synthetic/cddip/ckpt_67.pt",
        "/home/jiyun/workspace/curvelet_field/viking_data/cddip/ckpt.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if os.path.exists(p)), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"Missing ckpt. Tried: {', '.join(ckpt_candidates)}"
        )
    print(f"Using ckpt: {ckpt_path}")

    # ===== 데이터 로드 =====
    x_test = np.load(x_path).astype(np.float32)  # (N,64,256)
    y_test = np.load(y_path).astype(np.float32)  # (N,64,256)
    N = x_test.shape[0]
    print("Loaded:", x_test.shape, y_test.shape)

    # ===== 내부 스케일링 (입력은 정규화되지 않은 데이터) =====
    # diffusion 모델은 [-1,1] 범위를 가정하므로 내부적으로만 스케일링 후,
    # 최종 출력은 원래 스케일로 복원한다.
    scale_factor = float(np.max(np.abs(x_test)))
    if scale_factor <= 0:
        raise ValueError("Invalid scale_factor from x_test (all zeros).")
    x_test = normalize_to_minus1_1(x_test, scale_factor)
    y_test = normalize_to_minus1_1(y_test, scale_factor)
    print(f"Internal normalization scale_factor: {scale_factor:.6f}")

    # ===== 설정 =====
    # Paper setting: k=25 timesteps, DIP steps start at 50 and decay by 10 every 5 steps
    iter_num = 25
    dip_epochs = 50

    # ===== 디바이스 =====
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # ===== 전체 복원 =====
    y_hat = np.zeros_like(x_test, dtype=np.float32)
    psnr_list = []

    for n in range(N):
        recon = cddip_reconstruct_one(
            patch_trace_time=x_test[n],  # 측정값(결측 포함)
            device=device,
            ckpt_path=ckpt_path,
            iter_num=iter_num,
            dip_epochs=dip_epochs,
            tile_size=128,
            overlap=32,
            mask_from_measurement=True
        )
        if recon.shape != x_test[n].shape:
            raise ValueError(f"Reconstruction shape mismatch: {recon.shape} vs {x_test[n].shape}")
        y_hat[n] = recon

        # 입력 / 레이블 / 예측 / 잔차(레이블-예측) (원래 스케일로 복원)
        inp = (x_test[n] * scale_factor).copy()
        gt = (y_test[n] * scale_factor).copy()
        pred = (recon * scale_factor).copy()
        resid = gt - pred

        # PSNR (원본 스케일 기준)
        data_range = float(gt.max() - gt.min())
        if data_range <= 0:
            data_range = float(np.max(np.abs(gt)) * 2.0 + 1e-6)
        p = psnr(gt, pred, data_range=data_range)
        psnr_list.append(p)

        # 첫 번째 데이터만 이미지 저장 (gray)
        if n == 0:
            out_png = os.path.join(out_dir, "triplets", "patch_0000_67.png")
            save_quad_png(inp=inp, gt=gt, recon=pred, resid=resid, out_path=out_png)
            print(f"[{n+1}/{N}] PSNR={p:.2f}  saved: {out_png}")
        elif (n + 1) % 10 == 0:
            print(f"[{n+1}/{N}] PSNR={p:.2f}")

    # 결과 저장
    # 복원 결과는 원래 스케일로 저장
    y_hat_rescaled = y_hat * scale_factor
    np.save(os.path.join(out_dir, "cddip_pred_67.npy"), y_hat_rescaled)
    np.save(os.path.join(out_dir, "psnr_list_67.npy"), np.array(psnr_list, dtype=np.float32))
    print("Saved:", os.path.join(out_dir, "cddip_pred_67.npy"))
    print("Mean PSNR:", float(np.mean(psnr_list)))

    # 대표 1장(0번) 큰 그림도 저장(옵션)
    import matplotlib.pyplot as plt
    idx = 0
    fig = plt.figure(figsize=(12, 4))
    resid0 = (y_test[idx] * scale_factor) - y_hat_rescaled[idx]
    gt_lo, gt_hi = np.percentile((y_test[idx] * scale_factor).astype(np.float32), [1, 99])
    ax1 = fig.add_subplot(1, 4, 1); ax1.imshow(x_test[idx] * scale_factor, aspect="auto", vmin=gt_lo, vmax=gt_hi); ax1.set_title("Input"); ax1.axis("off")
    ax2 = fig.add_subplot(1, 4, 2); ax2.imshow(y_test[idx] * scale_factor, aspect="auto", vmin=gt_lo, vmax=gt_hi); ax2.set_title("Label"); ax2.axis("off")
    ax3 = fig.add_subplot(1, 4, 3); ax3.imshow(y_hat_rescaled[idx], aspect="auto", vmin=gt_lo, vmax=gt_hi); ax3.set_title("Pred"); ax3.axis("off")
    ax4 = fig.add_subplot(1, 4, 4); ax4.imshow(np.abs(resid0), aspect="auto", cmap="gray"); ax4.set_title("Resid"); ax4.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "example_triplet_matplotlib_67.png"), dpi=200)
    plt.close(fig)
    print("Saved example figure:", os.path.join(out_dir, "example_triplet_matplotlib_67.png"))


if __name__ == "__main__":
    main()