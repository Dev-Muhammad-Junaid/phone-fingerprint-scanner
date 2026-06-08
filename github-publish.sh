#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
#  github-publish.sh
#  Run this from Terminal on your Mac (inside the fingerprint_app folder)
#  to publish the project to GitHub.
#
#  Usage:
#    cd /path/to/fingerprint_app
#    chmod +x github-publish.sh
#    ./github-publish.sh YOUR_GITHUB_USERNAME phone-fingerprint-scanner
# ─────────────────────────────────────────────────────────────────────────────

set -e

GITHUB_USER="${1:-}"
REPO_NAME="${2:-phone-fingerprint-scanner}"

if [ -z "$GITHUB_USER" ]; then
  echo ""
  echo "Usage: ./github-publish.sh YOUR_GITHUB_USERNAME [repo-name]"
  echo "  e.g. ./github-publish.sh jsmith phone-fingerprint-scanner"
  echo ""
  exit 1
fi

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║     Fingerprint Scanner — GitHub Publish         ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── 1. Clean any stale git lock files ─────────────────────────────────────
rm -f .git/index.lock .git/HEAD.lock .git/COMMIT_EDITMSG.lock 2>/dev/null || true

# ── 2. Configure git identity ─────────────────────────────────────────────
if [ -z "$(git config --global user.name 2>/dev/null)" ]; then
  read -p "Your full name for git commits: " GIT_NAME
  git config --global user.name "$GIT_NAME"
fi
if [ -z "$(git config --global user.email 2>/dev/null)" ]; then
  read -p "Your email for git commits: " GIT_EMAIL
  git config --global user.email "$GIT_EMAIL"
fi

# ── 3. Init git if not already done ───────────────────────────────────────
if [ ! -d ".git" ]; then
  git init
  git checkout -b main 2>/dev/null || git branch -M main
fi
git branch -M main 2>/dev/null || true

# ── 4. Stage and commit ───────────────────────────────────────────────────
git add .
git status --short

echo ""
echo "→ Creating initial commit…"
git commit -m "Initial release — Phone Fingerprint Scanner v1.0

- Burst capture with phase-correlation frame averaging
- Adaptive Gabor ridge enhancement (per-block FFT wavelength)
- Block-variance smart finger segmentation (Ratha et al.)
- RANSAC + LSD + spatial minutiae matching (3-method blend)
- Poincare index: core/delta detection, Whorl/Loop/Arch classification
- Interactive pre/post-capture mask editor
- Classic inked-print rendering
- 10-finger guided session with all-vs-all similarity matrix
- 3D WebGL viewer with height-map simulation
- Photometric stereo surface normal reconstruction
- Macro multi-shot stitching with pyramid blending
- Live verify: match new scan against all saved fingers
- Quality assessment (ridge frequency, OCL, minutiae count)
- Fully local — no cloud, no external APIs
- iPhone + Android compatible via HTTPS on local network" 2>/dev/null \
  || echo "  (nothing new to commit — already committed)"

# ── 5. Create GitHub repo and push ────────────────────────────────────────
if command -v gh &>/dev/null; then
  echo ""
  echo "→ GitHub CLI found — creating repo automatically…"
  gh repo create "$REPO_NAME" \
    --public \
    --description "Self-hosted phone fingerprint scanner with burst averaging, adaptive Gabor, RANSAC matching, and Poincaré classification" \
    --source=. \
    --remote=origin \
    --push
  echo ""
  echo "✅ Done! Your repo is live at: https://github.com/$GITHUB_USER/$REPO_NAME"
else
  echo ""
  echo "─────────────────────────────────────────────────────"
  echo "  GitHub CLI not found. Follow these steps:"
  echo ""
  echo "  1. Go to https://github.com/new"
  echo "  2. Repository name: $REPO_NAME"
  echo "  3. Set to Public, no README, no .gitignore, no license"
  echo "  4. Click 'Create repository'"
  echo "  5. Then run these commands:"
  echo ""
  echo "     git remote add origin https://github.com/$GITHUB_USER/$REPO_NAME.git"
  echo "     git branch -M main"
  echo "     git push -u origin main"
  echo ""
  echo "─────────────────────────────────────────────────────"

  read -p "Press Enter after you've created the repo on GitHub…" _
  git remote remove origin 2>/dev/null || true
  git remote add origin "https://github.com/$GITHUB_USER/$REPO_NAME.git"
  git push -u origin main
  echo ""
  echo "✅ Done! Your repo is live at: https://github.com/$GITHUB_USER/$REPO_NAME"
fi

# ── Cleanup ───────────────────────────────────────────────────────────────
echo ""
echo "→ Removing this publish script (it's not needed in the repo)"
git rm --cached github-publish.sh 2>/dev/null || true
rm -f github-publish.sh

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║  🎉  Project published to GitHub!               ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
