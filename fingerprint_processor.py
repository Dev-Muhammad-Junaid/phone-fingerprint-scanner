"""
Fingerprint Enhancement Pipeline
Stages: ROI mask → grayscale → normalize → CLAHE → Gabor ridge enhancement
        → binarize → morphological cleanup → skeletonize → minutiae detection
        + minutiae matching / similarity scoring
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize as ski_skeletonize
import base64
import math


# ─────────────────────────────────────────────
#  Utility helpers
# ─────────────────────────────────────────────

def _b64(img: np.ndarray, ext: str = ".png") -> str:
    """Encode a numpy image array to a base64 data-URI string."""
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def _decode_b64(data_uri: str) -> np.ndarray:
    """Decode a base64 data-URI back to a numpy BGR image."""
    header, encoded = data_uri.split(",", 1)
    buf = base64.b64decode(encoded)
    arr = np.frombuffer(buf, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _sharpness_score(gray: np.ndarray) -> float:
    """Laplacian variance — higher = sharper."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def select_sharpest(frames_b64: list) -> tuple:
    """Pick the sharpest frame from a list of base64-encoded images."""
    best_idx, best_score, best_img = 0, -1.0, None
    for i, b64 in enumerate(frames_b64):
        img = _decode_b64(b64)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        score = _sharpness_score(gray)
        if score > best_score:
            best_score, best_idx, best_img = score, i, img
    return best_idx, best_img


# ─────────────────────────────────────────────
#  Step 0a – Coarse elliptical crop
#  Fast first-pass: removes corners and
#  ensures the image is centred on the finger.
# ─────────────────────────────────────────────

def apply_elliptical_roi(img: np.ndarray,
                         x_ratio: float = 0.82,
                         y_ratio: float = 0.88) -> np.ndarray:
    """
    Apply an elliptical mask centred on the image.
    x_ratio / y_ratio control how much of each axis is kept (0–1).
    Matches the oval guide drawn on the camera preview.
    Returns the masked image cropped to the ellipse bounding box.
    """
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    a = int(w * x_ratio / 2)   # semi-axis x
    b = int(h * y_ratio / 2)   # semi-axis y
    cv2.ellipse(mask, (cx, cy), (a, b), 0, 0, 360, 255, -1)

    # Soften edges so there's no hard black ring artefact
    blur_r = max(3, min(a, b) // 10) | 1          # must be odd
    soft_mask = cv2.GaussianBlur(mask, (blur_r * 4 + 1, blur_r * 4 + 1), blur_r)

    if len(img.shape) == 3:
        mask3 = cv2.cvtColor(soft_mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        masked = (img.astype(np.float32) * mask3).astype(np.uint8)
    else:
        masked = (img.astype(np.float32) * (soft_mask.astype(np.float32) / 255.0)).astype(np.uint8)

    # Crop to bounding box of the ellipse
    x1 = max(0, cx - a)
    x2 = min(w, cx + a)
    y1 = max(0, cy - b)
    y2 = min(h, cy + b)
    return masked[y1:y2, x1:x2]


# ─────────────────────────────────────────────
#  Step 0b – Smart finger segmentation
#
#  Two-pass adaptive mask:
#  Pass 1 — brightness blob detection (flash
#    makes the fingertip much brighter than
#    any background).
#  Pass 2 — block variance (Ratha et al.):
#    blocks with low local variance contain no
#    ridge structure and are masked out.
#
#  Result: only genuine ridge-bearing pixels
#  reach the Gabor / skeleton / minutiae stages.
# ─────────────────────────────────────────────

def _bright_finger_mask(gray: np.ndarray) -> np.ndarray:
    """
    Detect the bright finger blob via Otsu thresholding.
    Returns a uint8 binary mask (255 = finger, 0 = background).
    Falls back to an all-ones mask if detection fails (e.g. already
    pre-cropped image with uniform brightness).
    """
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    _, thresh = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Keep only the largest connected bright region
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh,
                                                                    connectivity=8)
    if n_labels < 2:
        # No clear blob found — return full mask
        return np.full_like(gray, 255)

    # Sort by area (skip label 0 = background)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1

    finger_mask = np.zeros_like(gray)
    finger_mask[labels == largest_label] = 255

    # Dilate slightly to recover any edge pixels lost in thresholding
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    finger_mask = cv2.dilate(finger_mask, kernel, iterations=2)

    return finger_mask


def _variance_ridge_mask(gray: np.ndarray, block: int = 16,
                         var_thresh: float = 80.0) -> np.ndarray:
    """
    Block-variance segmentation (Ratha et al. 1995).
    Divides the image into block×block cells; cells whose local
    variance is below var_thresh are classified as background.
    Returns a float32 mask in [0, 1].
    """
    h, w   = gray.shape
    mask   = np.zeros((h, w), dtype=np.float32)
    gray_f = gray.astype(np.float32)

    for y in range(0, h, block):
        for x in range(0, w, block):
            patch = gray_f[y:y + block, x:x + block]
            if patch.size == 0:
                continue
            var = float(patch.var())
            if var >= var_thresh:
                mask[y:y + block, x:x + block] = 1.0

    # Morphological closing fills small holes inside the finger pad
    k_size = block * 3 + 1          # ~3 blocks wide
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    mask_u8 = (mask * 255).astype(np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                         (block, block)))

    # Gaussian feathering — eliminates hard edge artefacts
    feather_r = (block * 2 + 1) | 1
    soft = cv2.GaussianBlur(mask_u8.astype(np.float32),
                             (feather_r, feather_r), block * 0.7)
    return np.clip(soft / 255.0, 0.0, 1.0)


def build_finger_mask(gray: np.ndarray) -> np.ndarray:
    """
    Block-variance segmentation only.
    Brightness-blob detection was removed — it excluded valid ridge areas
    on darker fingers and in uneven flash conditions.
    """
    variance = _variance_ridge_mask(gray)
    # Gentle smooth to avoid sharp boundary rings
    combined = cv2.GaussianBlur(variance, (15, 15), 6)
    return np.clip(combined, 0.0, 1.0)


def apply_smart_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a float32 [0,1] mask to a grayscale or BGR image."""
    if len(img.shape) == 3:
        m3 = np.stack([mask, mask, mask], axis=-1)
        return (img.astype(np.float32) * m3).astype(np.uint8)
    return (img.astype(np.float32) * mask).astype(np.uint8)


# ─────────────────────────────────────────────
#  Step 1 – Grayscale
# ─────────────────────────────────────────────

def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ─────────────────────────────────────────────
#  Step 2 – Normalize contrast
# ─────────────────────────────────────────────

def normalize(gray: np.ndarray) -> np.ndarray:
    norm = np.zeros_like(gray)
    cv2.normalize(gray, norm, 0, 255, cv2.NORM_MINMAX)
    return norm


# ─────────────────────────────────────────────
#  Step 3 – CLAHE enhancement
# ─────────────────────────────────────────────

def apply_clahe(gray: np.ndarray,
                clip_limit: float = 3.0,
                tile_grid: tuple = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


# ─────────────────────────────────────────────
#  Step 4 – Adaptive Gabor filter bank
#
#  Instead of one global ridge-wavelength (λ=10),
#  we estimate the dominant ridge period per block
#  via FFT, build a smooth frequency map, then
#  filter the image at several discrete λ values
#  and blend the results per-pixel.
#
#  This handles the natural variation in ridge
#  spacing (tighter at the core, wider at edges).
# ─────────────────────────────────────────────

def _gabor_kernel(ksize, sigma, theta, lambd, gamma):
    return cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0,
                              ktype=cv2.CV_32F)


def _block_ridge_wavelength(patch: np.ndarray) -> float | None:
    """
    Estimate dominant ridge wavelength (px) in a small image patch using FFT.
    Returns None if the estimate is unreliable.
    """
    h, w = patch.shape
    if h < 8 or w < 8:
        return None
    win   = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f     = np.fft.fft2(patch.astype(np.float32) * win)
    power = np.abs(np.fft.fftshift(f)) ** 2
    cy, cx = h // 2, w // 2
    Y, X  = np.ogrid[:h, :w]
    R     = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)
    r_lo, r_hi = max(1.0, min(h, w) / 22.0), min(h, w) / 6.0
    band  = (R >= r_lo) & (R <= r_hi)
    if not band.any():
        return None
    masked = power * band
    peak_idx = np.unravel_index(masked.argmax(), masked.shape)
    peak_r   = float(R[peak_idx])
    if peak_r < 0.5:
        return None
    wavelength = min(h, w) / peak_r
    return float(wavelength) if 6.0 <= wavelength <= 22.0 else None


def build_ridge_frequency_map(clahe: np.ndarray, block: int = 32) -> np.ndarray:
    """
    Return a float32 map (same shape as clahe) where each pixel holds the
    estimated local ridge wavelength in the range [6, 22] px.
    Blocks where estimation fails fall back to 10 px.
    """
    h, w   = clahe.shape
    DEFAULT = 10.0
    gh = math.ceil(h / block)
    gw = math.ceil(w / block)
    grid = np.full((gh, gw), DEFAULT, dtype=np.float32)
    for gy in range(gh):
        for gx in range(gw):
            patch = clahe[gy * block: min((gy + 1) * block, h),
                          gx * block: min((gx + 1) * block, w)]
            lam = _block_ridge_wavelength(patch)
            if lam is not None:
                grid[gy, gx] = lam
    freq_map = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    freq_map = cv2.GaussianBlur(freq_map,
                                (block * 2 + 1, block * 2 + 1),
                                block * 0.5)
    return np.clip(freq_map, 6.0, 22.0)


def apply_gabor_bank(gray: np.ndarray,
                     num_orientations: int = 8,
                     ksize: int = 31,
                     sigma: float = 4.0,
                     lambd: float = 10.0,      # kept for API compat; ignored
                     gamma: float = 0.5,
                     freq_map: np.ndarray = None) -> np.ndarray:
    """
    Adaptive Gabor bank.  If freq_map is supplied (e.g. pre-computed from
    CLAHE), it is used directly.  Otherwise a fresh map is built from gray.

    Discrete λ values are precomputed; per-pixel blending selects the right
    response without any per-pixel Python loop.
    """
    if freq_map is None:
        freq_map = build_ridge_frequency_map(gray)

    h, w  = gray.shape
    gray_f = gray.astype(np.float32)

    # Discrete wavelengths spanning the fingerprint range
    lambdas = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]

    # Precompute max-orientation response for each λ
    responses: dict[float, np.ndarray] = {}
    for lam in lambdas:
        acc = np.zeros((h, w), dtype=np.float32)
        for i in range(num_orientations):
            theta  = i * math.pi / num_orientations
            kernel = _gabor_kernel(ksize, sigma, theta, lam, gamma)
            acc    = np.maximum(acc, cv2.filter2D(gray_f, cv2.CV_32F, kernel))
        responses[lam] = acc

    # Blend responses per-pixel using the frequency map (vectorised)
    result = np.zeros((h, w), dtype=np.float32)
    lam_arr = np.array(lambdas, dtype=np.float32)

    for i in range(len(lambdas) - 1):
        lo, hi = lambdas[i], lambdas[i + 1]
        mask   = (freq_map >= lo) & (freq_map < hi)
        if not mask.any():
            continue
        t = np.clip((freq_map - lo) / (hi - lo), 0.0, 1.0)
        result += mask * ((1.0 - t) * responses[lo] + t * responses[hi])

    # Clamp extremes
    result[freq_map <  lambdas[0]]  = responses[lambdas[0]] [freq_map <  lambdas[0]]
    result[freq_map >= lambdas[-1]] = responses[lambdas[-1]][freq_map >= lambdas[-1]]

    acc_norm = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
    return acc_norm.astype(np.uint8)


# ─────────────────────────────────────────────
#  Step 5 – Binarization
# ─────────────────────────────────────────────

def binarize(enhanced: np.ndarray) -> np.ndarray:
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15, C=4
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return binary


# ─────────────────────────────────────────────
#  Step 6 – Skeletonize (thinning to 1-pixel ridges)
# ─────────────────────────────────────────────

def skeletonize(binary: np.ndarray) -> np.ndarray:
    bool_img = binary.astype(bool)
    thin = ski_skeletonize(bool_img)
    return (thin * 255).astype(np.uint8)


# ─────────────────────────────────────────────
#  Step 7 – Minutiae detection
# ─────────────────────────────────────────────

def _cn(skel: np.ndarray, r: int, c: int) -> int:
    """Crossing number at pixel (r,c)."""
    neighbours = [
        skel[r - 1, c],     skel[r - 1, c + 1],
        skel[r,     c + 1], skel[r + 1, c + 1],
        skel[r + 1, c],     skel[r + 1, c - 1],
        skel[r,     c - 1], skel[r - 1, c - 1],
    ]
    n = [1 if v > 0 else 0 for v in neighbours]
    return sum(abs(n[i] - n[(i + 1) % 8]) for i in range(8)) // 2


def detect_minutiae(skeleton: np.ndarray,
                    border_margin: int = 12) -> dict:
    """Return ridge endings and bifurcations as (x, y) lists.
    Ignores minutiae near the image border (often artefacts)."""
    endings, bifurcations = [], []
    h, w = skeleton.shape
    skel = (skeleton > 0).astype(np.uint8)
    m = border_margin
    for r in range(m, h - m):
        for c in range(m, w - m):
            if skel[r, c] == 0:
                continue
            cn = _cn(skel, r, c)
            if cn == 1:
                endings.append((c, r))
            elif cn == 3:
                bifurcations.append((c, r))
    return {"endings": endings, "bifurcations": bifurcations}


def draw_minutiae(base_img: np.ndarray, minutiae: dict) -> np.ndarray:
    """Draw colour-coded minutiae on a BGR overlay."""
    overlay = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR) if len(base_img.shape) == 2 else base_img.copy()
    for (x, y) in minutiae["endings"]:
        cv2.circle(overlay, (x, y), 4, (0, 255, 80), -1)    # green  = ending
    for (x, y) in minutiae["bifurcations"]:
        cv2.circle(overlay, (x, y), 4, (0, 100, 255), -1)   # orange = bifurcation
    return overlay


# ─────────────────────────────────────────────
#  Step 8 – Ridge orientation map
# ─────────────────────────────────────────────

def orientation_map(gray: np.ndarray, block: int = 16) -> np.ndarray:
    h, w = gray.shape
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            gx_b = gx[y:y + block, x:x + block]
            gy_b = gy[y:y + block, x:x + block]
            vx = 2 * np.sum(gx_b * gy_b)
            vy = np.sum(gx_b ** 2 - gy_b ** 2)
            angle = 0.5 * math.atan2(vx, vy) + math.pi / 2
            cx, cy = x + block // 2, y + block // 2
            length = block // 2 - 2
            dx = int(length * math.cos(angle))
            dy = int(length * math.sin(angle))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 220, 255), 1)
    return vis


# ─────────────────────────────────────────────
#  Poincaré index — singularity detection and
#  fingerprint pattern-type classification
#  (Whorl / Loop / Arch / Tented Arch)
# ─────────────────────────────────────────────

def _build_orient_rad(clahe: np.ndarray, block: int = 16) -> np.ndarray:
    """
    Compute per-block ridge orientation (radians, in [0, π)) and return a
    full-size float32 array where every pixel in the block carries the
    block's orientation value.  Used by the Poincaré index computation.
    """
    h, w    = clahe.shape
    orient  = np.zeros((h, w), dtype=np.float32)
    gx      = cv2.Sobel(clahe.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy      = cv2.Sobel(clahe.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            gx_b = gx[y:y + block, x:x + block]
            gy_b = gy[y:y + block, x:x + block]
            vx   = 2.0 * float((gx_b * gy_b).sum())
            vy   = float(((gx_b ** 2) - (gy_b ** 2)).sum())
            ang  = 0.5 * math.atan2(vx, vy) + math.pi / 2   # [0, π)
            orient[y:y + block, x:x + block] = ang

    return orient


def _poincare_index(orient_rad: np.ndarray,
                    block: int = 16,
                    threshold: float = 0.9) -> dict:
    """
    Compute Poincaré index at every grid cell.

    For each 3×3 neighbourhood of block-centres the Poincaré index is
    the total angular change going round the loop, divided by π:
      +1 → core (ridge line converges)
      −1 → delta (three ridge systems meet)

    Returns {"cores": [(x,y)…], "deltas": [(x,y)…], "type": str}.
    """
    h, w   = orient_rad.shape
    step   = block
    cores, deltas = [], []

    for y in range(step, h - step, step):
        for x in range(step, w - step, step):
            neighbours = [
                orient_rad[y - step, x - step],
                orient_rad[y - step, x        ],
                orient_rad[y - step, x + step ],
                orient_rad[y,        x + step ],
                orient_rad[y + step, x + step ],
                orient_rad[y + step, x        ],
                orient_rad[y + step, x - step ],
                orient_rad[y,        x - step ],
            ]
            total = 0.0
            for k in range(8):
                d = neighbours[(k + 1) % 8] - neighbours[k]
                # Wrap angular difference to (−π/2, π/2]
                if   d >  math.pi / 2: d -= math.pi
                elif d < -math.pi / 2: d += math.pi
                total += d

            idx = total / math.pi
            if   idx >  threshold: cores.append((x, y))
            elif idx < -threshold: deltas.append((x, y))

    # --- pattern classification ---
    nc, nd = len(cores), len(deltas)
    if   nc == 0 and nd == 0: ptype = "Arch"
    elif nc == 1 and nd == 0: ptype = "Tented Arch"
    elif nc == 1 and nd == 1: ptype = "Loop"
    elif nc >= 2 and nd >= 2: ptype = "Whorl"
    elif nc >= 2:              ptype = "Whorl"
    else:                      ptype = "Loop"

    return {"cores": cores, "deltas": deltas, "type": ptype}


def _draw_poincare(base_bgr: np.ndarray,
                   poincare: dict,
                   radius: int = 10) -> np.ndarray:
    """
    Render Poincaré singularities on a BGR image.
      Cores  → filled cyan circle
      Deltas → filled yellow triangle (drawn as circle for simplicity)
    """
    vis = base_bgr.copy()
    for (x, y) in poincare["cores"]:
        cv2.circle(vis, (x, y), radius, (255, 220, 0), -1)   # cyan
        cv2.circle(vis, (x, y), radius, (200, 160, 0),  1)
    for (x, y) in poincare["deltas"]:
        pts = np.array([
            [x,          y - radius],
            [x - radius, y + radius],
            [x + radius, y + radius],
        ], dtype=np.int32)
        cv2.fillPoly(vis, [pts], (0, 200, 255))               # yellow
        cv2.polylines(vis, [pts], True, (0, 140, 200), 1)
    return vis


# ─────────────────────────────────────────────
#  Multi-frame burst averaging
#  Align all burst frames to the sharpest via
#  phase correlation then sharpness-weighted
#  average — reduces noise, improves SNR.
# ─────────────────────────────────────────────

def average_burst_frames(frames_b64: list) -> tuple:
    """
    Given a list of base64-encoded BGR frames from a burst capture:
    1. Find the sharpest frame (Laplacian variance).
    2. Align every other frame to it via cv2.phaseCorrelate (sub-pixel).
    3. Compute a weighted average using sharpness as the weight.

    Returns (best_idx, averaged_bgr_image).
    Falls back to just the sharpest if only one frame or alignment fails.
    """
    if len(frames_b64) == 1:
        img = _decode_b64(frames_b64[0])
        return 0, img

    imgs   = [_decode_b64(b) for b in frames_b64]
    grays  = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
    scores = [_sharpness_score(g) for g in grays]
    best_idx = int(np.argmax(scores))

    ref_f32 = grays[best_idx].astype(np.float32)
    h, w    = ref_f32.shape

    acc     = np.zeros((h, w, 3), dtype=np.float64)
    total_w = 0.0

    for i, (img, gray) in enumerate(zip(imgs, grays)):
        if i == best_idx:
            shift = (0.0, 0.0)
        else:
            try:
                shift, _resp = cv2.phaseCorrelate(ref_f32,
                                                   gray.astype(np.float32))
            except Exception:
                shift = (0.0, 0.0)

        # Translate frame to align with reference
        M_align = np.float32([[1, 0, -shift[0]],
                               [0, 1, -shift[1]]])
        aligned = cv2.warpAffine(img, M_align, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)

        w_score  = max(scores[i], 1e-9)
        acc     += aligned.astype(np.float64) * w_score
        total_w += w_score

    if total_w < 1e-9:
        return best_idx, imgs[best_idx]

    averaged = np.clip(acc / total_w, 0, 255).astype(np.uint8)
    return best_idx, averaged


# ─────────────────────────────────────────────
#  RANSAC-based rigid alignment for matching
# ─────────────────────────────────────────────

def _sim_transform_2pts(p1_src: np.ndarray, p2_src: np.ndarray,
                         p1_dst: np.ndarray, p2_dst: np.ndarray):
    """
    Compute 4-DOF similarity transform (rotation + isotropic scale + tx,ty)
    that maps (p1_src, p2_src) → (p1_dst, p2_dst).
    Returns a 2×3 float32 matrix, or None if the pair is degenerate.
    Rejects scale factors outside [0.4, 2.5].
    """
    dx_s   = p2_src - p1_src
    dx_d   = p2_dst - p1_dst
    len_sq = float(np.dot(dx_s, dx_s))
    if len_sq < 1.0:
        return None
    scale = math.sqrt(float(np.dot(dx_d, dx_d)) / len_sq)
    if not (0.4 <= scale <= 2.5):
        return None
    theta = (math.atan2(float(dx_d[1]), float(dx_d[0]))
             - math.atan2(float(dx_s[1]), float(dx_s[0])))
    cs = math.cos(theta) * scale
    sn = math.sin(theta) * scale
    rx = cs * float(p1_src[0]) - sn * float(p1_src[1])
    ry = sn * float(p1_src[0]) + cs * float(p1_src[1])
    tx = float(p1_dst[0]) - rx
    ty = float(p1_dst[1]) - ry
    return np.array([[cs, -sn, tx],
                     [sn,  cs, ty]], dtype=np.float32)


def _apply_sim(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply a 2×3 similarity matrix to an Nx2 point array."""
    if len(pts) == 0:
        return pts
    h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)])
    return (M @ h.T).T


def _ransac_match(ends_a: list, bifs_a: list,
                  ends_b: list, bifs_b: list,
                  n_iter: int = 400, tol: int = 12):
    """
    RANSAC minutiae matching.

    For each iteration: sample 2 random minutiae from A and 2 from B,
    compute the 4-DOF similarity that maps B-pair → A-pair, apply to all B,
    count inliers (aligned-B points within `tol` px of any A point).
    Keep the best result across all iterations.

    Returns (inlier_count, inlier_ratio 0–1, best_M or None).
    """
    all_a = list(ends_a) + list(bifs_a)
    all_b = list(ends_b) + list(bifs_b)

    if len(all_a) < 3 or len(all_b) < 3:
        return 0, 0.0, None

    pts_a = np.array(all_a, dtype=np.float32)
    pts_b = np.array(all_b, dtype=np.float32)
    na, nb = len(pts_a), len(pts_b)

    best_n = 0
    best_M = None
    rng    = np.random.default_rng(0)

    for _ in range(n_iter):
        i1, i2 = rng.choice(na, 2, replace=False)
        j1, j2 = rng.choice(nb, 2, replace=False)

        M = _sim_transform_2pts(pts_b[j1], pts_b[j2],
                                 pts_a[i1], pts_a[i2])
        if M is None:
            continue

        aligned_b = _apply_sim(pts_b, M)

        # Vectorised: min distance from each aligned-B point to the nearest A
        diff      = aligned_b[:, np.newaxis, :] - pts_a[np.newaxis, :, :]
        dists     = np.sqrt((diff * diff).sum(axis=2))   # (nb, na)
        n_inliers = int((dists.min(axis=1) <= tol).sum())

        if n_inliers > best_n:
            best_n = n_inliers
            best_M = M.copy()

    denom = max(na, nb, 1)
    return best_n, best_n / denom, best_M


# ─────────────────────────────────────────────
#  Local Structure Descriptor (LSD) matching
#  Rotation- & scale-invariant neighbourhood
#  fingerprint — second opinion when RANSAC
#  can't find a good transform (few points).
# ─────────────────────────────────────────────

def _lsd_descriptor(pts: list, k: int = 6) -> np.ndarray:
    """
    For each point store: (a) sorted distances to k nearest neighbours
    normalised by the closest distance, and (b) angles to those neighbours
    relative to the nearest-neighbour direction.
    Result: float32 array (n, 2k) — scale + rotation invariant.
    """
    n = len(pts)
    if n == 0:
        return np.zeros((0, 2 * k), dtype=np.float32)
    arr  = np.array(pts, dtype=np.float32)
    desc = np.zeros((n, 2 * k), dtype=np.float32)
    for i in range(n):
        diffs  = arr - arr[i]
        dists  = np.sqrt((diffs * diffs).sum(axis=1))
        dists[i] = np.inf
        nn_idx = np.argsort(dists)[:k]
        nd     = dists[nn_idx].copy()
        angles = np.arctan2(diffs[nn_idx, 1], diffs[nn_idx, 0])
        if nd[0] > 1e-6:
            nd = nd / nd[0]
        angles = angles - angles[0]   # relative to nearest neighbour
        act = min(k, len(nn_idx))
        desc[i, :act]     = nd[:act]
        desc[i, k:k + act] = angles[:act]
    return desc


def _lsd_match(ends_a: list, bifs_a: list,
               ends_b: list, bifs_b: list,
               threshold: float = 0.45, k: int = 6):
    """
    Greedy one-to-one LSD matching.
    Type agreement ±10 %; type mismatch −15 %.
    Returns (matched_count, ratio 0–1).
    """
    pts_a   = list(ends_a) + list(bifs_a)
    pts_b   = list(ends_b) + list(bifs_b)
    types_a = ['e'] * len(ends_a) + ['b'] * len(bifs_a)
    types_b = ['e'] * len(ends_b) + ['b'] * len(bifs_b)

    if not pts_a or not pts_b:
        return 0, 0.0

    da = _lsd_descriptor(pts_a, k)
    db = _lsd_descriptor(pts_b, k)

    matched = 0
    used    = set()

    for i, ta in enumerate(types_a):
        best_sim = threshold
        best_j   = -1
        for j, tb in enumerate(types_b):
            if j in used:
                continue
            sim = float(1.0 - np.tanh(np.abs(da[i] - db[j]).mean()))
            sim = min(sim * 1.10, 1.0) if ta == tb else sim * 0.85
            if sim > best_sim:
                best_sim, best_j = sim, j
        if best_j >= 0:
            matched += 1
            used.add(best_j)

    denom = max(len(pts_a), len(pts_b), 1)
    return matched, matched / denom


# ─────────────────────────────────────────────
#  Minutiae matching / similarity scoring
# ─────────────────────────────────────────────

def _spatial_match(set_a: list, set_b: list, tolerance: int) -> int:
    """Count how many points in set_a have a close partner in set_b."""
    matched = 0
    used = set()
    for (x1, y1) in set_a:
        best_dist = tolerance + 1
        best_j = -1
        for j, (x2, y2) in enumerate(set_b):
            if j in used:
                continue
            d = math.hypot(x1 - x2, y1 - y2)
            if d < best_dist:
                best_dist = d
                best_j = j
        if best_j >= 0:
            matched += 1
            used.add(best_j)
    return matched


def compare_minutiae(minutiae_a: dict, minutiae_b: dict,
                     tolerance: int = 12) -> dict:
    """
    Multi-method minutiae matching — three complementary approaches:

    1. RANSAC similarity alignment (handles rotation, scale, translation)
       Best when both scans have ≥ 10 minutiae; 400 random seed pairs.

    2. Local Structure Descriptor (LSD) matching
       Rotation- and scale-invariant neighbourhood fingerprint.
       Reliable fallback when RANSAC can't align (too few points).

    3. Simple spatial matching (baseline, generous 2× tolerance)
       Fast sanity check; score blended in at low weight.

    Final score = max( 0.60·RANSAC + 0.40·LSD,  0.85·spatial )
    so spatial can only win if both better methods fail completely.
    """
    ends_a = minutiae_a.get("endings", [])
    bifs_a = minutiae_a.get("bifurcations", [])
    ends_b = minutiae_b.get("endings", [])
    bifs_b = minutiae_b.get("bifurcations", [])

    total_a = len(ends_a) + len(bifs_a)
    total_b = len(ends_b) + len(bifs_b)

    # ── Method 1: RANSAC ──────────────────────────────────────────────
    ransac_n, ransac_ratio, _ = _ransac_match(
        ends_a, bifs_a, ends_b, bifs_b, n_iter=400, tol=tolerance)

    # ── Method 2: LSD ────────────────────────────────────────────────
    lsd_n, lsd_ratio = _lsd_match(ends_a, bifs_a, ends_b, bifs_b)

    # ── Method 3: simple spatial (wide tolerance) ────────────────────
    end_matches = _spatial_match(ends_a, ends_b, tolerance * 2)
    bif_matches = _spatial_match(bifs_a, bifs_b, tolerance * 2)
    spatial_n   = end_matches + bif_matches
    spatial_ratio = spatial_n / max(total_a, total_b, 1)

    # ── Blend ────────────────────────────────────────────────────────
    # Give RANSAC more weight when both sets are large enough to be reliable
    if total_a >= 10 and total_b >= 10:
        combined_ratio = 0.60 * ransac_ratio + 0.40 * lsd_ratio
    else:
        # Too few points for RANSAC to be confident → equal blend
        combined_ratio = 0.50 * ransac_ratio + 0.50 * lsd_ratio

    final_ratio = max(combined_ratio, spatial_ratio * 0.85)
    score       = round(min(final_ratio * 100, 100.0), 1)
    matched     = max(ransac_n, spatial_n)

    # ── Confidence bands ─────────────────────────────────────────────
    if score >= 55:
        confidence = "high"
        verdict    = "Very likely the same finger"
    elif score >= 35:
        confidence = "medium"
        verdict    = "Possibly the same finger"
    elif score >= 18:
        confidence = "low"
        verdict    = "Unlikely to be the same finger"
    else:
        confidence = "none"
        verdict    = "Different finger (or poor scan quality)"

    return {
        "score":           score,
        "confidence":      confidence,
        "verdict":         verdict,
        "matched":         matched,
        "end_matches":     end_matches,
        "bif_matches":     bif_matches,
        "total_a":         total_a,
        "total_b":         total_b,
        "ends_a":          len(ends_a),
        "ends_b":          len(ends_b),
        "bifs_a":          len(bifs_a),
        "bifs_b":          len(bifs_b),
        "methods": {
            "ransac":  round(ransac_ratio  * 100, 1),
            "lsd":     round(lsd_ratio     * 100, 1),
            "spatial": round(spatial_ratio * 100, 1),
        },
    }


# ─────────────────────────────────────────────
#  Classic inked-print rendering
#  Produces the black-ridges-on-white look of
#  a traditional ink-rolled fingerprint card.
# ─────────────────────────────────────────────

def render_classic_print(skeleton: np.ndarray,
                          mask:     np.ndarray) -> np.ndarray:
    """
    Render ridges as thin black ink on a white background —
    like a rolled ink fingerprint card.

    Uses the skeleton (1-px ridges) as the source because it gives
    clean, continuous lines. Two steps:
      1. Morphological closing (3×3) to bridge tiny gaps in the
         skeleton so all ridge lines are connected.
      2. Single 1-px dilation to give each line a hair of ink body
         without making them look thick or blocky.
      3. Invert → black ridges on white.
      4. Mask border clean.
    """
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT,    (2, 2))

    # Close micro-gaps in the skeleton so lines are continuous
    joined = cv2.morphologyEx(skeleton, cv2.MORPH_CLOSE, k3, iterations=1)

    # Single thin dilation — adds ~1 px of ink body per side
    thickened = cv2.dilate(joined, k2, iterations=1)

    # Black ridges on white paper
    inked = cv2.bitwise_not(thickened)

    # Clean border outside finger area
    outside = (mask < 0.20).astype(np.uint8)
    inked[outside == 1] = 255

    return inked


# ─────────────────────────────────────────────
#  Quality assessment  (fingerprint validity)
# ─────────────────────────────────────────────

def _ridge_frequency_score(clahe: np.ndarray) -> float:
    """
    Check whether the image contains a ridge pattern at the expected
    spatial frequency (7–20 px per ridge period).

    Method: compute the 2-D FFT power spectrum, integrate radial bands,
    and measure what fraction of total power falls in the fingerprint band.
    Returns a value 0.0–1.0.
    """
    h, w   = clahe.shape
    f      = np.fft.fft2(clahe.astype(np.float32))
    fshift = np.fft.fftshift(f)
    power  = np.abs(fshift) ** 2

    cy, cx = h // 2, w // 2
    Y, X   = np.ogrid[:h, :w]
    R      = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)

    # Spatial frequencies: cycles / pixel  (skip DC at r=0)
    # Ridge period 7–20 px  →  freq 1/20–1/7 cyc/px
    # In pixel-radius terms: r_px = freq * min(h,w)
    min_dim = min(h, w)
    r_lo    = min_dim / 20.0   # 1/20 cyc/px
    r_hi    = min_dim / 7.0    # 1/7  cyc/px

    band_mask  = (R >= r_lo) & (R <= r_hi)
    total_pow  = float(power[R > 1].sum())   # exclude DC
    band_pow   = float(power[band_mask].sum())

    if total_pow < 1e-9:
        return 0.0
    ratio = band_pow / total_pow
    # A real fingerprint typically shows ratio > 0.20; random texture < 0.10
    return float(np.clip((ratio - 0.05) / 0.25, 0.0, 1.0))


def _ocl_score(clahe: np.ndarray, block: int = 16) -> float:
    """
    Orientation Certainty Level — measures how coherent the ridge
    directions are across the image.  High = organised ridges,
    low = no dominant orientation (noise / non-finger).
    Returns 0.0–1.0.
    """
    gx = cv2.Sobel(clahe.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clahe.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    h, w = clahe.shape
    ocl_vals = []
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            gx_b = gx[y:y + block, x:x + block]
            gy_b = gy[y:y + block, x:x + block]
            gxx = float((gx_b ** 2).sum())
            gyy = float((gy_b ** 2).sum())
            gxy = float((gx_b * gy_b).sum())
            denom = gxx + gyy
            if denom < 1e-6:
                continue
            ocl = math.sqrt((gxx - gyy) ** 2 + (2 * gxy) ** 2) / denom
            ocl_vals.append(ocl)

    if not ocl_vals:
        return 0.0
    avg = float(np.mean(ocl_vals))
    # Real fingerprints: avg OCL ~ 0.5–0.85; random images: < 0.25
    return float(np.clip((avg - 0.15) / 0.55, 0.0, 1.0))


def assess_quality(clahe_img: np.ndarray,
                   skeleton:  np.ndarray,
                   minutiae:  dict) -> dict:
    """
    Assess whether the processed image is actually a fingerprint.

    Returns:
        score     – overall quality 0–100
        valid     – True if score >= 30
        reason    – plain-English explanation shown in the UI
        checks    – dict of individual sub-scores (0–1 each)
    """
    total_min = len(minutiae["endings"]) + len(minutiae["bifurcations"])

    # Individual checks
    freq_score = _ridge_frequency_score(clahe_img)   # 0-1
    ocl        = _ocl_score(clahe_img)               # 0-1

    # Minutiae score: < 8 = 0, 8-15 = partial, > 30 = full
    if total_min < 8:
        min_score = 0.0
    elif total_min < 15:
        min_score = (total_min - 8) / 7.0 * 0.5
    elif total_min < 30:
        min_score = 0.5 + (total_min - 15) / 15.0 * 0.5
    else:
        min_score = 1.0

    # Weighted composite:  frequency 40%, OCL 35%, minutiae 25%
    composite = 0.40 * freq_score + 0.35 * ocl + 0.25 * min_score
    score     = round(composite * 100, 1)
    valid     = score >= 30

    # Human-readable verdict
    if score >= 70:
        reason = "Good fingerprint — clear ridge pattern detected."
    elif score >= 50:
        reason = "Acceptable scan — some noise but ridge pattern present."
    elif score >= 30:
        reason = "Weak scan — try pressing your finger flatter and closer to the camera."
    elif total_min < 8:
        reason = "Too few ridge features detected. Make sure a fingertip is centred in the oval."
    elif freq_score < 0.2:
        reason = "No fingerprint ridge pattern found. This looks like a random surface or background."
    elif ocl < 0.3:
        reason = "No consistent ridge orientation. Try a different angle or better lighting."
    else:
        reason = "Poor image quality. Ensure good lighting and hold the phone very still."

    return {
        "score":      score,
        "valid":      valid,
        "reason":     reason,
        "checks": {
            "ridge_frequency": round(freq_score, 3),
            "orientation_certainty": round(ocl, 3),
            "minutiae_count": round(min_score, 3),
        },
    }


# ─────────────────────────────────────────────
#  Full pipeline entry point
# ─────────────────────────────────────────────

def process_fingerprint(img: np.ndarray) -> dict:
    """
    Run the full enhancement pipeline on a BGR image.
    Returns a dict with base64 images for each stage, minutiae counts,
    and raw minutiae coordinates for later matching.
    """
    # Stage 0a: coarse elliptical crop — fast, removes corners
    roi_img  = apply_elliptical_roi(img)

    # Stage 1: grayscale
    gray     = to_gray(roi_img)

    # Stage 2: normalize
    normed   = normalize(gray)

    # Stage 3: CLAHE
    clahe_img = apply_clahe(normed)

    # Stage 0b: smart finger mask — built from CLAHE so contrast is good
    #   Combines brightness-blob detection + block-variance segmentation.
    #   Apply to grayscale before Gabor so background never gets enhanced.
    finger_mask  = build_finger_mask(clahe_img)
    clahe_masked = apply_smart_mask(clahe_img, finger_mask)

    # Build an ROI visualisation that shows the segmented region
    roi_vis = apply_smart_mask(roi_img, finger_mask)

    # Stage 4: Gabor  (on masked CLAHE only)
    gabor_img = apply_gabor_bank(clahe_masked)
    gabor_img = apply_smart_mask(gabor_img, finger_mask)   # zero out any bleed

    # Stage 5: binarize
    binary   = binarize(gabor_img)

    # Stage 6: skeletonize
    skeleton = skeletonize(binary)

    # Zero background out of skeleton too (belt-and-suspenders)
    skel_mask = (finger_mask > 0.25).astype(np.uint8)
    skeleton  = skeleton * skel_mask

    # Stage 7: minutiae
    minutiae     = detect_minutiae(skeleton)
    minutiae_vis = draw_minutiae(skeleton, minutiae)

    # Stage 8: orientation map (use masked CLAHE for clean vectors)
    orient   = orientation_map(clahe_masked)

    # Final composite: minutiae overlay on masked CLAHE
    clahe_bgr = cv2.cvtColor(clahe_masked, cv2.COLOR_GRAY2BGR)
    final     = cv2.addWeighted(clahe_bgr, 0.4, minutiae_vis, 0.9, 0)

    # Classic inked-print rendering
    classic = render_classic_print(binary, finger_mask)

    # Quality assessment — must run after clahe + skeleton + minutiae
    quality = assess_quality(clahe_masked, skeleton, minutiae)

    # Poincaré index — core/delta detection + pattern type
    orient_rad   = _build_orient_rad(clahe_masked)
    poincare     = _poincare_index(orient_rad)
    poincare_vis = _draw_poincare(orient, poincare)

    # Encode mask for the editor (uint8 0-255, same size as clahe_masked)
    mask_vis = (finger_mask * 255).astype(np.uint8)

    return {
        "stages": {
            "roi":         _b64(roi_vis),
            "grayscale":   _b64(gray),
            "clahe":       _b64(clahe_masked),
            "gabor":       _b64(gabor_img),
            "binary":      _b64(binary),
            "skeleton":    _b64(skeleton),
            "orientation": _b64(poincare_vis),   # orientation map + singularities
            "minutiae":    _b64(minutiae_vis),
            "final":       _b64(final),
            "classic":     _b64(classic),
        },
        "stats": {
            "endings":        len(minutiae["endings"]),
            "bifurcations":   len(minutiae["bifurcations"]),
            "total_minutiae": len(minutiae["endings"]) + len(minutiae["bifurcations"]),
        },
        "minutiae_coords": {
            "endings":      minutiae["endings"],
            "bifurcations": minutiae["bifurcations"],
        },
        "quality":  quality,
        "poincare": {
            "type":   poincare["type"],
            "cores":  poincare["cores"],
            "deltas": poincare["deltas"],
        },
        "mask_b64":  _b64(mask_vis),
        "size":      {"w": gray.shape[1], "h": gray.shape[0]},
    }


# ─────────────────────────────────────────────
#  Pipeline variant: use a user-supplied mask
# ─────────────────────────────────────────────

def _run_pipeline_from_clahe(clahe_img: np.ndarray,
                              roi_img:   np.ndarray,
                              gray:      np.ndarray,
                              finger_mask: np.ndarray) -> dict:
    """
    Shared pipeline core: Gabor → binarize → skeleton → minutiae.
    Called by both process_fingerprint() and process_fingerprint_with_mask().
    finger_mask is float32 [0,1].
    """
    clahe_masked = apply_smart_mask(clahe_img, finger_mask)
    roi_vis      = apply_smart_mask(roi_img,   finger_mask)

    gabor_img  = apply_gabor_bank(clahe_masked)
    gabor_img  = apply_smart_mask(gabor_img, finger_mask)

    binary   = binarize(gabor_img)
    skeleton = skeletonize(binary)

    skel_mask = (finger_mask > 0.25).astype(np.uint8)
    skeleton  = skeleton * skel_mask

    minutiae     = detect_minutiae(skeleton)
    minutiae_vis = draw_minutiae(skeleton, minutiae)
    orient       = orientation_map(clahe_masked)

    clahe_bgr = cv2.cvtColor(clahe_masked, cv2.COLOR_GRAY2BGR)
    final     = cv2.addWeighted(clahe_bgr, 0.4, minutiae_vis, 0.9, 0)
    classic   = render_classic_print(skeleton, finger_mask)
    quality   = assess_quality(clahe_masked, skeleton, minutiae)
    mask_vis  = (finger_mask * 255).astype(np.uint8)

    # Poincaré index — core/delta detection + pattern type
    orient_rad  = _build_orient_rad(clahe_masked)
    poincare    = _poincare_index(orient_rad)
    poincare_vis = _draw_poincare(orient, poincare)

    return {
        "stages": {
            "roi":         _b64(roi_vis),
            "grayscale":   _b64(gray),
            "clahe":       _b64(clahe_masked),
            "gabor":       _b64(gabor_img),
            "binary":      _b64(binary),
            "skeleton":    _b64(skeleton),
            "orientation": _b64(poincare_vis),   # orientation + singularities
            "minutiae":    _b64(minutiae_vis),
            "final":       _b64(final),
            "classic":     _b64(classic),
        },
        "stats": {
            "endings":        len(minutiae["endings"]),
            "bifurcations":   len(minutiae["bifurcations"]),
            "total_minutiae": len(minutiae["endings"]) + len(minutiae["bifurcations"]),
        },
        "minutiae_coords": {
            "endings":      minutiae["endings"],
            "bifurcations": minutiae["bifurcations"],
        },
        "quality":   quality,
        "poincare":  {
            "type":   poincare["type"],
            "cores":  poincare["cores"],
            "deltas": poincare["deltas"],
        },
        "mask_b64": _b64(mask_vis),
        "size":     {"w": gray.shape[1], "h": gray.shape[0]},
    }


def process_fingerprint_with_mask(img: np.ndarray,
                                   user_mask_gray: np.ndarray) -> dict:
    """
    Like process_fingerprint() but uses a caller-supplied grayscale mask
    (uint8, same spatial dimensions as the post-ellipse crop) instead of
    the auto-generated smart mask.

    user_mask_gray: single-channel uint8 image — white (255) = include,
                    black (0) = exclude.  Intermediate values are supported.
    """
    roi_img   = apply_elliptical_roi(img)
    gray      = to_gray(roi_img)
    normed    = normalize(gray)
    clahe_img = apply_clahe(normed)

    # Resize user mask to match clahe dimensions
    h, w = clahe_img.shape[:2]
    if user_mask_gray.shape[:2] != (h, w):
        user_mask_gray = cv2.resize(user_mask_gray, (w, h),
                                    interpolation=cv2.INTER_LINEAR)

    # Convert to float [0,1] and feather edges for smooth boundaries
    finger_mask = user_mask_gray.astype(np.float32) / 255.0
    finger_mask = cv2.GaussianBlur(finger_mask, (9, 9), 3)
    finger_mask = np.clip(finger_mask, 0.0, 1.0)

    return _run_pipeline_from_clahe(clahe_img, roi_img, gray, finger_mask)
