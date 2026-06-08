# 🔬 Phone Fingerprint Scanner

A self-hosted fingerprint capture and analysis system that turns any iPhone (or Android) into a biometric scanner — no special hardware required. Run a local Flask server on your Mac, open the URL on your phone, and scan all 10 fingers with a full processing pipeline.

---

## ✨ Features

### Capture
- **Burst capture** — takes 5 rapid frames, phase-correlation aligns and sharpness-weights them into a single averaged image for better SNR
- **Real-time sharpness meter** — live Laplacian quality bar so you know when to hold still
- **Torch toggle** — works with iPhone flash for better ridge contrast
- **Oval guide overlay** — shows exactly where to position your fingertip
- **Macro mode** — multi-shot stitching with phase-correlation + pyramid blending for high-resolution captures

### Processing Pipeline
| Stage | What happens |
|-------|-------------|
| ① ROI isolation | Elliptical crop removes background corners |
| ② Smart segmentation | Block-variance (Ratha et al.) masks out non-ridge background; Gaussian-feathered float32 mask |
| ③ CLAHE | Contrast-limited adaptive histogram equalisation — compensates for uneven phone flash |
| ④ Adaptive Gabor | Per-block ridge wavelength estimated via FFT; 9 discrete filter banks (λ = 6–22 px) blended per-pixel |
| ⑤ Binarize | Adaptive threshold on Gabor output |
| ⑥ Skeletonize | Zhang-Suen thinning to 1-pixel ridges |
| ⑦ Minutiae detection | Crossing-number algorithm — finds ridge endings (green) and bifurcations (orange) |
| ⑧ Orientation + Poincaré | Block orientation map with Poincaré index singularity detection (cores/deltas) |
| ⑨ Classic ink print | Skeleton → morphological close → 1 px dilation → invert = rolled-ink look |
| ⑩ Quality assessment | Composite score from ridge frequency (FFT), orientation certainty (OCL), and minutiae count |

### Pattern Classification
Automatic Whorl / Loop / Arch / Tented Arch classification via Poincaré index singularity counting.

### Mask Editor
- Paint include/exclude regions **before or after** analysis
- Brush size slider, undo history, reset to auto-mask
- Re-send user-edited mask to server for reprocessing

### Matching & Verification
Three complementary algorithms run in parallel:

| Algorithm | What it does |
|-----------|-------------|
| **RANSAC** | 400-iteration random seed alignment — finds best rotation + scale + translation; counts inliers |
| **LSD** | Local Structure Descriptor — rotation/scale-invariant k-nearest-neighbour fingerprint |
| **Spatial** | Direct pixel-distance baseline with 2× tolerance |

Final score = 60 % RANSAC + 40 % LSD (equal blend when fewer than 10 minutiae), floored by spatial.

### Session & Library
- **10-finger guided session** — step-by-step capture of all fingers with auto-save
- **All-vs-all similarity matrix** — heatmap comparing every saved finger pair
- **Gallery** — browse and review every saved scan stage-by-stage
- **Live verify** — capture live, rank all saved fingers by similarity
- **Clear all** — wipe all stored biometric data with one tap

### 3D Viewer
- Interactive WebGL cylinder with fingerprint texture
- Per-block height-map simulation from ridge density
- Orbit, zoom, light rotation controls

### Advanced
- **Photometric stereo** — 3-image surface normal reconstruction (3 lighting angles)
- **Macro stitching** — up to 15 overlapping shots stitched to one wide image

---

## 🚀 Quick Start

### Requirements
- **macOS** (Apple Silicon or Intel)
- **Python 3.9+**
- **OpenSSL** (pre-installed on macOS)
- iPhone or Android on the **same Wi-Fi network** as your Mac

### Run

```bash
git clone https://github.com/YOUR_USERNAME/phone-fingerprint-scanner.git
cd phone-fingerprint-scanner
chmod +x start.sh
./start.sh
```

`start.sh` will:
1. Create a Python virtual environment
2. Install all dependencies
3. Generate a self-signed SSL certificate (required for camera access on non-localhost)
4. Print the URL to open on your phone

Open the printed URL on your phone. Your browser will warn about the self-signed certificate — tap **Advanced → Proceed** (it's your own local server).

---

## 📱 Usage

1. **Select a finger** from the grid (right thumb, left index, etc.)
2. Tap **⚡ Burst Capture** — hold your fingertip steady in the oval
3. Optionally **edit the mask** to refine the area before processing
4. Review the **enhancement stages**, quality score, and pattern type
5. Tap **💾 Save** to store to the library
6. Go to **🔎 Verify** to compare two saved fingers or scan live

### Tips for best results
- Use **good lighting or torch**; sunlight or a lamp works well
- **Press flat** — more ridge surface area = more minutiae
- Hold **5–8 cm** from the lens (standard camera) or 2–3 cm (macro mode)
- Wet your finger slightly if ridges are too faint
- Re-scan if quality score is below 50 %

---

## 🗂 Project Structure

```
phone-fingerprint-scanner/
├── app.py                    # Flask server — all API routes
├── fingerprint_processor.py  # Core CV pipeline + matching algorithms
├── advanced_processor.py     # Stitching, photometric stereo, 3D height-map
├── templates/
│   ├── index.html            # Main PWA-style frontend (single-page)
│   └── view3d.html           # Three.js 3D viewer page
├── fingerprints/             # Scan storage (auto-created, gitignored)
├── requirements.txt
└── start.sh                  # One-shot setup + launch script
```

---

## ⚙️ API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/process` | Process burst frames → pipeline result |
| POST | `/api/reprocess` | Re-run pipeline with a user-drawn mask |
| POST | `/api/save` | Save processed scan to disk |
| GET | `/api/fingerprints` | All saved fingerprints summary |
| GET | `/api/fingerprints/<label>` | Single finger detail + scan list |
| GET | `/api/fingerprints/<label>/<id>/stages` | Stage images for a saved scan |
| GET | `/api/compare/<a>/<b>` | Side-by-side image comparison |
| GET | `/api/verify/<a>/<b>` | Minutiae match score for two saved fingers |
| POST | `/api/verify/live` | Match live burst against all saved fingers |
| GET | `/api/matrix` | All-vs-all similarity matrix |
| POST | `/api/stitch` | Stitch macro burst frames |
| POST | `/api/stereo` | Photometric stereo reconstruction |
| GET | `/api/heightmap/<label>/<id>` | 3D height-map data |
| POST | `/api/clear` | Delete all stored scans |

---

## 🔒 Privacy & Security

- All processing is **100 % local** — no data ever leaves your machine
- Biometric scan data is stored in `fingerprints/` on your own computer only
- SSL certificate is self-signed and generated fresh per machine — never shared
- The server binds to `0.0.0.0:8080` so your phone can reach it on the local network; **do not run on public/untrusted networks**
- To wipe all biometric data: tap **🗑 Clear all scans** in the Session tab, or `rm -rf fingerprints/*/`

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| Flask | HTTP server and routing |
| opencv-python | Image processing, Gabor filters, morphology |
| numpy | Vectorised numerical operations |
| scikit-image | Zhang-Suen skeletonization |
| Pillow | Image encoding fallback |

---

## 🧪 Algorithm References

- **Ratha et al. (1995)** — Block-variance fingerprint segmentation
- **Hong et al. (1998)** — Gabor filter ridge enhancement
- **Cappelli et al. (2010)** — Minutia Cylinder Code (MCC) concepts
- **Kovesi (1999)** — Orientation Certainty Level (OCL) quality measure
- **Poincaré index** — Singularity detection and pattern type classification (Kucken & Newell 2004)
- **RANSAC** — Fischler & Bolles (1981) random sample consensus for alignment

---

## 📄 License

MIT License — free to use, modify, and distribute.
