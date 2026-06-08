"""
Fingerprint Capture & Analysis Server
Run: ./start.sh  (or python app.py directly)
Open https://<your-mac-ip>:8080 on your phone (same WiFi)
"""

import os
import json
import time
import base64
import cv2
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

from fingerprint_processor import (
    select_sharpest,
    average_burst_frames,
    process_fingerprint,
    process_fingerprint_with_mask,
    compare_minutiae,
    _decode_b64,
)
from advanced_processor import (
    stitch_macro_images,
    photometric_stereo,
    heightmap_from_2d,
)

# ── Config ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
FP_DIR   = BASE_DIR / "fingerprints"
FP_DIR.mkdir(exist_ok=True)

FINGER_LABELS = [
    "right_thumb", "right_index", "right_middle", "right_ring", "right_pinky",
    "left_thumb",  "left_index",  "left_middle",  "left_ring",  "left_pinky",
]

app = Flask(__name__)


# ── Metadata helpers ──────────────────────────────────────────────────────────

def _finger_dir(label: str) -> Path:
    d = FP_DIR / label
    d.mkdir(exist_ok=True)
    return d

def _meta_path(label: str) -> Path:
    return _finger_dir(label) / "meta.json"

def _load_meta(label: str) -> dict:
    p = _meta_path(label)
    return json.loads(p.read_text()) if p.exists() else {"label": label, "scans": []}

def _save_meta(label: str, meta: dict):
    _meta_path(label).write_text(json.dumps(meta, indent=2))

def _latest_scan(label: str):
    meta = _load_meta(label)
    return meta["scans"][-1] if meta["scans"] else None


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", fingers=FINGER_LABELS)


# ── Process (burst → pipeline, does NOT save) ─────────────────────────────────
@app.route("/api/process", methods=["POST"])
def api_process():
    data   = request.get_json(force=True)
    frames = data.get("frames", [])
    label  = data.get("label", "unknown")
    if not frames:
        return jsonify({"error": "No frames provided"}), 400

    # average_burst_frames aligns all frames via phase correlation then
    # builds a sharpness-weighted composite — better SNR than single frame.
    best_idx, avg_img = average_burst_frames(frames)
    result = process_fingerprint(avg_img)
    result["best_frame_index"] = best_idx
    result["label"] = label
    return jsonify(result)


# ── Re-process with a user-edited mask ────────────────────────────────────────
@app.route("/api/reprocess", methods=["POST"])
def api_reprocess():
    """
    Re-run the pipeline using a user-drawn mask instead of the auto mask.
    Body: { "frame": "<bgr_b64>", "mask": "<grayscale_b64>", "label": "..." }
      frame – the original best frame from the burst (stored client-side)
      mask  – white = include, black = exclude (painted by the user)
    """
    data      = request.get_json(force=True)
    frame_b64 = data.get("frame", "")
    mask_b64  = data.get("mask",  "")
    label     = data.get("label", "unknown")

    if not frame_b64 or not mask_b64:
        return jsonify({"error": "frame and mask are required"}), 400

    img      = _decode_b64(frame_b64)
    mask_img = _decode_b64(mask_b64)

    # Convert mask to single-channel grayscale
    if len(mask_img.shape) == 3:
        mask_gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask_img

    result = process_fingerprint_with_mask(img, mask_gray)
    result["label"] = label
    return jsonify(result)


# ── Save processed scan to disk ───────────────────────────────────────────────
@app.route("/api/save", methods=["POST"])
def api_save():
    data            = request.get_json(force=True)
    label           = data.get("label", "unknown")
    stages          = data.get("stages", {})
    stats           = data.get("stats", {})
    minutiae_coords = data.get("minutiae_coords", {})   # ← NEW: save coords

    if not stages:
        return jsonify({"error": "Nothing to save"}), 400

    ts   = int(time.time())
    fdir = _finger_dir(label)

    # Save final image
    final_b64 = stages.get("final", stages.get("skeleton", ""))
    img_path  = fdir / f"scan_{ts}.png"
    if final_b64:
        _, enc = final_b64.split(",", 1)
        img_path.write_bytes(base64.b64decode(enc))

    # Save every stage image
    stage_paths = {}
    for stage_name, b64 in stages.items():
        p = fdir / f"scan_{ts}_{stage_name}.png"
        _, enc = b64.split(",", 1)
        p.write_bytes(base64.b64decode(enc))
        stage_paths[stage_name] = str(p.relative_to(BASE_DIR))

    # Append to metadata — include minutiae coords for matching
    meta = _load_meta(label)
    meta["scans"].append({
        "id":              ts,
        "timestamp":       ts,
        "stats":           stats,
        "minutiae_coords": minutiae_coords,   # ← stored
        "final_img":       str(img_path.relative_to(BASE_DIR)),
        "stages":          stage_paths,
    })
    _save_meta(label, meta)
    return jsonify({"ok": True, "scan_id": ts, "label": label})


# ── All fingerprints summary ──────────────────────────────────────────────────
@app.route("/api/fingerprints")
def api_fingerprints():
    return jsonify({
        label: {"count": len(_load_meta(label)["scans"]),
                "scans": _load_meta(label)["scans"]}
        for label in FINGER_LABELS
    })


# ── Single finger detail ──────────────────────────────────────────────────────
@app.route("/api/fingerprints/<label>")
def api_finger_detail(label: str):
    if label not in FINGER_LABELS:
        return jsonify({"error": "Unknown finger label"}), 404
    return jsonify(_load_meta(label))


# ── Stage images for a saved scan ────────────────────────────────────────────
@app.route("/api/fingerprints/<label>/<int:scan_id>/stages")
def api_scan_stages(label: str, scan_id: int):
    meta = _load_meta(label)
    scan = next((s for s in meta["scans"] if s["id"] == scan_id), None)
    if not scan:
        return jsonify({"error": "Scan not found"}), 404

    stages_b64 = {}
    for stage_name, rel_path in scan.get("stages", {}).items():
        full_path = BASE_DIR / rel_path
        if full_path.exists():
            stages_b64[stage_name] = (
                "data:image/png;base64,"
                + base64.b64encode(full_path.read_bytes()).decode()
            )
    return jsonify({"stages": stages_b64, "stats": scan.get("stats", {})})


# ── Visual compare (images side-by-side) ─────────────────────────────────────
@app.route("/api/compare/<label_a>/<label_b>")
def api_compare(label_a: str, label_b: str):
    def _final_b64(label):
        s = _latest_scan(label)
        if not s:
            return None
        p = BASE_DIR / s.get("final_img", "")
        return ("data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()) if p.exists() else None

    sa = _latest_scan(label_a)
    sb = _latest_scan(label_b)
    return jsonify({
        "label_a": label_a, "label_b": label_b,
        "image_a": _final_b64(label_a),
        "image_b": _final_b64(label_b),
        "stats_a": sa["stats"] if sa else {},
        "stats_b": sb["stats"] if sb else {},
    })


# ── Verify / match two saved fingers  (NEW) ──────────────────────────────────
@app.route("/api/verify/<label_a>/<label_b>")
def api_verify(label_a: str, label_b: str):
    """Compare the latest saved scan of two fingers using minutiae matching."""
    sa = _latest_scan(label_a)
    sb = _latest_scan(label_b)
    if not sa:
        return jsonify({"error": f"No saved scan for {label_a}"}), 404
    if not sb:
        return jsonify({"error": f"No saved scan for {label_b}"}), 404

    coords_a = sa.get("minutiae_coords", {})
    coords_b = sb.get("minutiae_coords", {})
    if not coords_a or not coords_b:
        return jsonify({"error": "Saved scans predate coordinate storage — re-save the scans."}), 400

    result = compare_minutiae(coords_a, coords_b)
    result["label_a"] = label_a
    result["label_b"] = label_b
    return jsonify(result)


# ── Verify a fresh (unsaved) scan against a stored finger  (NEW) ─────────────
@app.route("/api/verify/live", methods=["POST"])
def api_verify_live():
    """
    Compare a new burst capture against every saved finger and return ranked matches.
    Body: { "frames": [...], "label": "right_thumb" }   ← label is just for display
    """
    data   = request.get_json(force=True)
    frames = data.get("frames", [])
    if not frames:
        return jsonify({"error": "No frames provided"}), 400

    _, avg_img   = average_burst_frames(frames)
    live_result  = process_fingerprint(avg_img)
    live_coords  = live_result["minutiae_coords"]
    live_stats   = live_result["stats"]

    matches = []
    for label in FINGER_LABELS:
        scan = _latest_scan(label)
        if not scan or not scan.get("minutiae_coords"):
            continue
        cmp = compare_minutiae(live_coords, scan["minutiae_coords"])
        cmp["label"] = label
        matches.append(cmp)

    matches.sort(key=lambda x: x["score"], reverse=True)
    return jsonify({
        "live_stats": live_stats,
        "live_stages": live_result["stages"],
        "matches": matches,
    })


# ── Clear all scans ───────────────────────────────────────────────────────────
@app.route("/api/clear", methods=["POST"])
def api_clear():
    """Delete every scan file and reset all metadata."""
    import shutil
    for label in FINGER_LABELS:
        d = _finger_dir(label)
        # Remove everything inside the finger dir
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
        # Reset meta
        _save_meta(label, {"label": label, "scans": []})
    return jsonify({"ok": True})


# ── All-vs-all comparison matrix ──────────────────────────────────────────────
@app.route("/api/matrix")
def api_matrix():
    """
    Compute similarity between every pair of fingers that has a saved scan.
    Returns labels list + 2-D scores array (None where no scan exists).
    """
    # Load coords for every finger that has at least one scan
    coords = {}
    for label in FINGER_LABELS:
        scan = _latest_scan(label)
        if scan and scan.get("minutiae_coords"):
            coords[label] = scan["minutiae_coords"]

    labels = list(coords.keys())
    n = len(labels)
    matrix = [[None] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 100.0
            else:
                result = compare_minutiae(coords[labels[i]], coords[labels[j]])
                matrix[i][j] = result["score"]

    return jsonify({"labels": labels, "matrix": matrix})


# ── Macro stitch ─────────────────────────────────────────────────────────────
@app.route("/api/stitch", methods=["POST"])
def api_stitch():
    """Stitch 2–4 overlapping macro frames into one wide fingerprint image."""
    data   = request.get_json(force=True)
    frames = data.get("frames", [])
    label  = data.get("label", "unknown")
    if len(frames) < 2:
        return jsonify({"error": "Need at least 2 frames to stitch"}), 400
    result = stitch_macro_images(frames)
    if "error" in result:
        return jsonify(result), 400
    # Run full pipeline on the stitched image
    from fingerprint_processor import _decode_b64
    stitched_img = _decode_b64(result["stitched"])
    pipeline     = process_fingerprint(stitched_img)
    pipeline["stitched_raw"] = result["stitched"]
    pipeline["stitch_method"] = result.get("method", "unknown")
    pipeline["label"] = label
    return jsonify(pipeline)


# ── Photometric stereo ────────────────────────────────────────────────────────
@app.route("/api/stereo", methods=["POST"])
def api_stereo():
    """
    Reconstruct surface normals from 3 images at different lighting angles.
    Body: { "frames": [b64_left, b64_top, b64_right], "label": "..." }
    """
    data   = request.get_json(force=True)
    frames = data.get("frames", [])
    if len(frames) < 3:
        return jsonify({"error": "Need exactly 3 frames (left light, top light, right light)"}), 400
    result = photometric_stereo(frames)
    return jsonify(result)


# ── Height map for 3D viewer ──────────────────────────────────────────────────
@app.route("/api/heightmap/<label>/<int:scan_id>")
def api_heightmap(label: str, scan_id: int):
    """Generate height map data for the 3D viewer from a saved scan."""
    meta = _load_meta(label)
    scan = next((s for s in meta["scans"] if s["id"] == scan_id), None)
    if not scan:
        return jsonify({"error": "Scan not found"}), 404

    stages = scan.get("stages", {})
    clahe_path = BASE_DIR / stages.get("clahe", "")
    skel_path  = BASE_DIR / stages.get("skeleton", "")
    if not clahe_path.exists() or not skel_path.exists():
        return jsonify({"error": "Stage images missing — re-scan this finger"}), 404

    clahe_b64 = "data:image/png;base64," + base64.b64encode(clahe_path.read_bytes()).decode()
    skel_b64  = "data:image/png;base64," + base64.b64encode(skel_path.read_bytes()).decode()
    coords    = scan.get("minutiae_coords", {})
    result    = heightmap_from_2d(clahe_b64, skel_b64, coords)
    result["label"]   = label
    result["scan_id"] = scan_id
    result["stats"]   = scan.get("stats", {})
    return jsonify(result)


# ── 3D viewer page ────────────────────────────────────────────────────────────
@app.route("/view3d/<label>/<int:scan_id>")
def view3d(label: str, scan_id: int):
    return render_template("view3d.html", label=label, scan_id=scan_id)


# ── Serve saved images ────────────────────────────────────────────────────────
@app.route("/fingerprints/<path:filename>")
def serve_fingerprint(filename):
    return send_from_directory(FP_DIR, filename)


# ── Boot ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import subprocess
    PORT = 8080

    try:
        local_ip = subprocess.check_output(["ipconfig", "getifaddr", "en0"], text=True).strip()
    except Exception:
        try:
            local_ip = subprocess.check_output(["ipconfig", "getifaddr", "en1"], text=True).strip()
        except Exception:
            local_ip = "127.0.0.1"

    cert = BASE_DIR / "cert.pem"
    key  = BASE_DIR / "key.pem"
    if cert.exists() and key.exists():
        ssl_context = (str(cert), str(key))
        proto = "https"
    else:
        ssl_context = None
        proto = "http"
        print("  ⚠️  No SSL cert — camera requires HTTPS. Run ./start.sh first.")

    print(f"\n{'='*55}")
    print("  🔬 Fingerprint Capture Server")
    print(f"{'='*55}")
    print(f"  Local:   {proto}://127.0.0.1:{PORT}")
    print(f"  Network: {proto}://{local_ip}:{PORT}")
    print(f"{'='*55}\n")

    app.run(host="0.0.0.0", port=PORT, debug=False, ssl_context=ssl_context)
