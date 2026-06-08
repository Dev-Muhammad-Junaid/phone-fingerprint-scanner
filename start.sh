#!/bin/bash
# ─────────────────────────────────────────────────────────
#  Fingerprint Scanner — one-shot startup script
#  Run this once from Terminal inside the fingerprint_app folder
# ─────────────────────────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║      Fingerprint Scanner — Setup         ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# 1. Check Python
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 not found. Install from https://python.org"
  exit 1
fi
echo "✓ Python $(python3 --version)"

# 2. Create virtualenv if not present
if [ ! -d "venv" ]; then
  echo "→ Creating virtual environment…"
  python3 -m venv venv
fi
source venv/bin/activate

# 3. Install dependencies
echo "→ Installing packages (first run takes ~1 min)…"
pip install --upgrade pip -q
pip install flask opencv-python numpy scikit-image Pillow -q

echo ""
echo "✓ All packages installed"

# 4. Create fingerprints storage dir
mkdir -p fingerprints

# 5. Generate self-signed SSL cert (needed for camera on non-localhost)
if [ ! -f cert.pem ] || [ ! -f key.pem ]; then
  echo "→ Generating self-signed SSL certificate…"
  openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem \
    -days 365 -nodes -subj "/CN=fingerprint-scanner" \
    -addext "subjectAltName=IP:$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo 127.0.0.1)" \
    2>/dev/null
  echo "✓ SSL certificate created"
fi

# 6. Get local IP for phone access
LOCAL_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "127.0.0.1")

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║  Open this URL on your phone (same WiFi) ║"
echo "║                                          ║"
printf "║  https://%-32s║\n" "$LOCAL_IP:8080"
echo "║                                          ║"
echo "║  ⚠️  Tap 'Advanced → Proceed' if browser  ║"
echo "║  warns about the self-signed certificate ║"
echo "╚══════════════════════════════════════════╝"
echo ""
echo "Press Ctrl+C to stop the server."
echo ""

python3 app.py
