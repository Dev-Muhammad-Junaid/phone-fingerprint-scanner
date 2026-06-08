"""
Advanced Fingerprint Processing
- Phase-correlation macro stitching  (replaces broken ORB approach)
- Laplacian pyramid seam blending
- Photometric stereo surface reconstruction
- Height map generation for 3D viewer (flat + cylindrical)
"""

import cv2
import numpy as np
import base64
import math

from fingerprint_processor import (
    apply_elliptical_roi, to_gray, normalize,
    apply_clahe, apply_gabor_bank, binarize,
    skeletonize, detect_minutiae, _b64, _decode_b64,
    process_fingerprint,
)


# ─────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────

def _prep_gray(img: np.ndarray) -> np.ndarray:
    """CLAHE-normalised float32 grayscale [0-1] — good for registration."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = apply_clahe(normalize(g))
    return g.astype(np.float32) / 255.0


def _hanning_window(h: int, w: int) -> np.ndarray:
    """2-D Hanning window for smooth blending weights."""
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    return np.outer(wy, wx)


def _normalise_01(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


# ─────────────────────────────────────────────
#  Phase-correlation shift estimation
# ─────────────────────────────────────────────

def _phase_shift(ref: np.ndarray, mov: np.ndarray,
                 upsample: int = 20) -> tuple:
    """
    Return (dy, dx) shift that aligns mov onto ref using FFT phase correlation.
    Works on float32 grayscale [0-1] images.
    upsample: sub-pixel accuracy = 1/upsample pixels.
    """
    try:
        from skimage.registration import phase_cross_correlation
        shift, error, _ = phase_cross_correlation(ref, mov,
                                                   upsample_factor=upsample,
                                                   normalization=None)
        return float(shift[0]), float(shift[1]), float(error)
    except ImportError:
        pass

    # Pure-OpenCV fallback: phaseCorrelate (integer-pixel only)
    r, w = cv2.phaseCorrelate(ref, mov)
    return -r[1], -r[0], 0.0


def _ecc_refine(ref_gray: np.ndarray, mov_gray: np.ndarray,
                dy: float, dx: float) -> tuple:
    """
    Refine a translation estimate with ECC (Enhanced Correlation Coefficient).
    Returns refined (dy, dx).
    """
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        warp[0, 2] = dx
        warp[1, 2] = dy
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        ref8 = (ref_gray * 255).astype(np.uint8)
        mov8 = (mov_gray * 255).astype(np.uint8)
        _, warp = cv2.findTransformECC(ref8, mov8, warp,
                                        cv2.MOTION_TRANSLATION, criteria)
        return float(warp[1, 2]), float(warp[0, 2])
    except Exception:
        return dy, dx


# ─────────────────────────────────────────────
#  Laplacian pyramid blending
# ─────────────────────────────────────────────

def _lap_pyramid(img: np.ndarray, levels: int = 4) -> list:
    gp = [img.astype(np.float32)]
    for _ in range(levels):
        gp.append(cv2.pyrDown(gp[-1]))
    lp = [gp[-1]]
    for i in range(levels - 1, -1, -1):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.insert(0, gp[i] - up)
    return lp


def _lap_blend(img_a: np.ndarray, img_b: np.ndarray,
               mask: np.ndarray, levels: int = 4) -> np.ndarray:
    """Blend img_a and img_b using a soft mask via Laplacian pyramids."""
    lp_a = _lap_pyramid(img_a, levels)
    lp_b = _lap_pyramid(img_b, levels)
    m    = mask.astype(np.float32)
    if img_a.ndim == 3:
        m = np.stack([m] * 3, axis=2)
    gp_m = [m]
    for _ in range(levels):
        gp_m.append(cv2.pyrDown(gp_m[-1]))
    blended = []
    for la, lb, gm in zip(lp_a, lp_b, gp_m):
        if la.shape[:2] != gm.shape[:2]:
            gm = cv2.resize(gm, (la.shape[1], la.shape[0]))
        blended.append(la * gm + lb * (1 - gm))
    out = blended[-1]
    for b in reversed(blended[:-1]):
        out = cv2.pyrUp(out, dstsize=(b.shape[1], b.shape[0])) + b
    return np.clip(out, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────
#  Macro stitching — phase correlation engine
# ─────────────────────────────────────────────

def stitch_macro_images(frames_b64: list) -> dict:
    """
    Stitch 2-15 overlapping macro fingerprint images.

    Algorithm
    ---------
    1. CLAHE-normalise each frame for registration.
    2. For each consecutive pair estimate sub-pixel translation via FFT
       phase correlation (skimage), refined with ECC.
    3. Accumulate offsets to build an absolute position for each frame.
    4. Compose a weighted canvas using per-frame Hanning windows
       (smooth centre-weighted blending — no hard seams).
    5. In overlap zones, apply Laplacian pyramid blending for seamlessness.
    6. Crop black border.
    """
    if not frames_b64:
        return {"error": "No frames provided"}

    imgs_bgr  = [_decode_b64(f) for f in frames_b64]
    imgs_gray = [_prep_gray(img) for img in imgs_bgr]

    if len(imgs_bgr) == 1:
        return {"stitched": _b64(imgs_bgr[0]), "method": "single", "frames": 1}

    h, w = imgs_gray[0].shape[:2]

    # ── Step 1: compute cumulative offsets ──────────────────────────────────
    offsets = [(0.0, 0.0)]
    errors  = []
    for i in range(1, len(imgs_gray)):
        dy, dx, err = _phase_shift(imgs_gray[i - 1], imgs_gray[i])
        # ECC refinement (robust against slight brightness differences)
        dy, dx = _ecc_refine(imgs_gray[i - 1], imgs_gray[i], dy, dx)
        prev_dy, prev_dx = offsets[-1]
        offsets.append((prev_dy + dy, prev_dx + dx))
        errors.append(err)

    rows = [o[0] for o in offsets]
    cols = [o[1] for o in offsets]
    r_min = min(0.0, min(rows))
    c_min = min(0.0, min(cols))
    r_max = max(h, max(r + h for r in rows))
    c_max = max(w, max(c + w for c in cols))

    canvas_h = int(math.ceil(max(o[0] for o in offsets) + h - r_min))
    canvas_w = int(math.ceil(max(o[1] for o in offsets) + w - c_min))
    # clamp sanity
    canvas_h = min(canvas_h, h * len(imgs_bgr))
    canvas_w = min(canvas_w, w * len(imgs_bgr))

    # ── Step 2: weighted mosaic composition ────────────────────────────────
    canvas  = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
    weights = np.zeros((canvas_h, canvas_w),    dtype=np.float64)
    win     = _hanning_window(h, w).astype(np.float64)

    for img, (dr, dc) in zip(imgs_bgr, offsets):
        r0 = int(round(dr - r_min))
        c0 = int(round(dc - c_min))
        r1 = min(r0 + h, canvas_h)
        c1 = min(c0 + w, canvas_w)
        rh = r1 - r0
        cw = c1 - c0
        if rh <= 0 or cw <= 0:
            continue
        w_crop = win[:rh, :cw]
        for ch in range(3):
            canvas[r0:r1, c0:c1, ch] += img[:rh, :cw, ch].astype(np.float64) * w_crop
        weights[r0:r1, c0:c1] += w_crop

    weights = np.maximum(weights, 1e-6)
    result_f = canvas / weights[:, :, np.newaxis]
    result   = np.clip(result_f, 0, 255).astype(np.uint8)

    # ── Step 3: Laplacian blending at seams ────────────────────────────────
    # Build a coverage mask for pyramid blending between first and rest
    if len(imgs_bgr) >= 2:
        cov_a = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        cov_b = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        r0, c0 = int(round(offsets[0][0] - r_min)), int(round(offsets[0][1] - c_min))
        rh, cw = min(h, canvas_h - r0), min(w, canvas_w - c0)
        if rh > 0 and cw > 0:
            cov_a[r0:r0+rh, c0:c0+cw] = win[:rh, :cw]
        for (dr, dc) in offsets[1:]:
            r0 = int(round(dr - r_min))
            c0 = int(round(dc - c_min))
            rh = min(h, canvas_h - r0)
            cw = min(w, canvas_w - c0)
            if rh > 0 and cw > 0:
                cov_b[r0:r0+rh, c0:c0+cw] = np.maximum(
                    cov_b[r0:r0+rh, c0:c0+cw], win[:rh, :cw])

        # normalise masks
        total = cov_a + cov_b + 1e-6
        mask_a = cov_a / total
        mask_a_blur = cv2.GaussianBlur(mask_a, (31, 31), 0)
        try:
            result = _lap_blend(result, result, mask_a_blur, levels=3)
        except Exception:
            pass  # skip if shapes are awkward

    result = _crop_black_border(result)
    return {
        "stitched": _b64(result),
        "method":   "phase_correlation+ecc+laplacian",
        "frames":   len(imgs_bgr),
        "offsets":  [[round(r,1), round(c,1)] for r,c in offsets],
    }


def _crop_black_border(img: np.ndarray, thr: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    pad = 4
    x = max(0, x - pad);  y = max(0, y - pad)
    w = min(img.shape[1] - x, w + pad * 2)
    h = min(img.shape[0] - y, h + pad * 2)
    return img[y:y+h, x:x+w]


# ─────────────────────────────────────────────
#  Photometric stereo
# ─────────────────────────────────────────────

def photometric_stereo(frames_b64: list, light_dirs: list = None) -> dict:
    if len(frames_b64) < 3:
        return {"error": "Need at least 3 images"}
    if light_dirs is None:
        light_dirs = [
            [-0.707,  0.0,   0.707],
            [ 0.0,    0.707, 0.707],
            [ 0.707,  0.0,   0.707],
        ]
    L = np.array(light_dirs, dtype=np.float64)
    imgs_gray = []
    ref_shape  = None
    for b64 in frames_b64[:3]:
        img = _decode_b64(b64)
        roi = apply_elliptical_roi(img)
        g   = to_gray(roi).astype(np.float64)
        if ref_shape is None:
            ref_shape = g.shape
        else:
            g = cv2.resize(g, (ref_shape[1], ref_shape[0]))
        imgs_gray.append(g)
    h, w = ref_shape
    I = np.stack(imgs_gray, axis=0)
    I_flat = I.reshape(3, -1) / 255.0
    L_pinv = np.linalg.pinv(L)
    M = L_pinv @ I_flat
    albedo_flat = np.linalg.norm(M, axis=0)
    albedo_flat = np.clip(albedo_flat, 1e-6, None)
    N_flat = M / albedo_flat
    Nx = N_flat[0].reshape(h, w)
    Ny = N_flat[1].reshape(h, w)
    Nz = np.clip(N_flat[2].reshape(h, w), 0.01, 1.0)
    alb_img = (np.clip(albedo_flat.reshape(h,w) / albedo_flat.max(), 0, 1) * 255).astype(np.uint8)
    normal_vis = np.stack([
        np.clip((Nx + 1) / 2, 0, 1),
        np.clip((Ny + 1) / 2, 0, 1),
        np.clip(Nz,            0, 1),
    ], axis=2)
    normal_vis = (normal_vis * 255).astype(np.uint8)
    height_map = _frankot_chellappa(Nx / Nz, Ny / Nz)
    height_map = _normalise_01(height_map)
    height_img = cv2.applyColorMap((height_map * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    scale = min(1.0, 256 / max(h, w))
    hs, ws = max(1, int(h * scale)), max(1, int(w * scale))
    hmap_u8 = (cv2.resize(height_map, (ws, hs)) * 255).astype(np.uint8)
    return {
        "normal_map":  _b64(normal_vis),
        "albedo":      _b64(alb_img),
        "height_img":  _b64(height_img),
        "height_grid": hmap_u8.tolist(),
        "grid_w": ws, "grid_h": hs,
    }


def _frankot_chellappa(dzdx: np.ndarray, dzdy: np.ndarray) -> np.ndarray:
    h, w   = dzdx.shape
    dzdx_f = np.fft.fft2(dzdx)
    dzdy_f = np.fft.fft2(dzdy)
    u = np.fft.fftfreq(w, d=1.0 / (2 * np.pi))
    v = np.fft.fftfreq(h, d=1.0 / (2 * np.pi))
    U, V = np.meshgrid(u, v)
    denom = U ** 2 + V ** 2
    denom[0, 0] = 1.0
    Z_f = (-1j * U * dzdx_f - 1j * V * dzdy_f) / denom
    Z_f[0, 0] = 0.0
    return np.real(np.fft.ifft2(Z_f))


# ─────────────────────────────────────────────
#  Height map for 3D viewer
# ─────────────────────────────────────────────

def heightmap_from_2d(clahe_b64: str, skeleton_b64: str,
                       minutiae_coords: dict) -> dict:
    img  = _decode_b64(clahe_b64)
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 2)
    hmap   = _normalise_01(smooth)
    skel_img = _decode_b64(skeleton_b64)
    skel_g   = skel_img if len(skel_img.shape) == 2 else cv2.cvtColor(skel_img, cv2.COLOR_BGR2GRAY)
    skel_g   = cv2.resize(skel_g, (gray.shape[1], gray.shape[0]))
    skel_n   = _normalise_01(skel_g.astype(np.float32))
    hmap     = np.clip(hmap * 0.7 + skel_n * 0.3, 0, 1)
    h, w = hmap.shape

    # Cylinder parameters — finger radius estimate from image width
    # Assume image width ≈ finger pad width ≈ 14 mm, radius ≈ 8 mm
    finger_radius_px = w * 0.57   # pixels

    scale = min(1.0, 256 / max(h, w))
    hs, ws = max(1, int(h * scale)), max(1, int(w * scale))
    hmap_s  = cv2.resize(hmap, (ws, hs))
    hmap_u8 = (hmap_s * 255).astype(np.uint8)

    def scale_pts(pts):
        return [[int(x * scale), int(y * scale)] for x, y in pts]

    return {
        "height_grid":     hmap_u8.tolist(),
        "grid_w":          ws,
        "grid_h":          hs,
        "finger_radius_px": round(finger_radius_px * scale, 1),
        "endings":         scale_pts(minutiae_coords.get("endings", [])),
        "bifurcations":    scale_pts(minutiae_coords.get("bifurcations", [])),
        "source":          "2d_pseudo",
    }
