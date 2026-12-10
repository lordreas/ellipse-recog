#!/usr/bin/env bash
# Set-up of the ImLPR baseline (docs/baseline_imlpr.md section 1). Re-runnable; parts already there are kept.
#   scripts/imlpr/setup.sh code      the authors' code (GitHub tar of a fixed commit) and the DINOv2 hub code it loads
#   scripts/imlpr/setup.sh env       the environment data/work/envs/imlpr/venv (uv; torch of the main environment)
#   scripts/imlpr/setup.sh weights   the released checkpoint ImLPR_default.pth (the Google Drive link of the README;
#                                    public file, no login); refused while Google Drive answers "Quota exceeded"
#   scripts/imlpr/setup.sh all
# Downloads: generic client name; each archive is checked against the SHA-256 recorded here.
set -euo pipefail
E=/home/leonard/git/ellipse-recog/data/work/envs/imlpr
UA="generic-client"
IMLPR_COMMIT=97368e0182f0b3395a6dbd0f98121c32b6f72d25          # github.com/minwoo0611/ImLPR, main, 2025-09-25 release
IMLPR_SHA=10e87f0901e58bc2bbddfe209dcb7803618e57b874132c4d20f14d3130a91da2
DINO_COMMIT=7764ea0f912e53c92e82eb78a2a1631e92725fc8           # github.com/facebookresearch/dinov2 (Apache-2.0)
DINO_SHA=c27dcdaf50e9fb5bbdf2bb529da357716372e19c6afab17d5350f3f0094aed4b
CKPT_ID=1GQ6acDDXuKtLAEIY8kwoNvEwAcKK0xv8                        # README: "Pretrained Weights", ImLPR_default.pth

fetch_tar() {   # url sha dest
  local url="$1" sha="$2" dest="$3" tgz="$E/dl/$(basename "$3").tar.gz"
  [ -d "$dest" ] && { echo "$dest exists"; return; }
  mkdir -p "$E/dl" "$dest"
  curl -sSL -A "$UA" -o "$tgz" "$url"
  echo "$sha  $tgz" | sha256sum -c -
  tar -xzf "$tgz" -C "$dest" --strip-components=1
  find "$dest" -name __pycache__ -type d -prune -exec rm -rf {} +    # compiled files of the archive are not used
}

code() {
  fetch_tar "https://codeload.github.com/minwoo0611/ImLPR/tar.gz/$IMLPR_COMMIT" "$IMLPR_SHA" "$E/src"
  fetch_tar "https://codeload.github.com/facebookresearch/dinov2/tar.gz/$DINO_COMMIT" "$DINO_SHA" "$E/dinov2"
}

env_() {
  [ -x "$E/venv/bin/python" ] || env -u PYTHONPATH uv venv --python 3.11 "$E/venv"
  env -u PYTHONPATH VIRTUAL_ENV="$E/venv" uv pip install torch==2.15.0 numpy==2.4.4 scipy==1.17.1 \
    opencv-python==5.0.0.93 scikit-learn==1.9.1
}

weights() {
  local f="$E/weights/ImLPR_default.pth"
  if [ -s "$f" ] && [ "$(head -c 2 "$f")" = "PK" ]; then echo "$f exists"; sha256sum "$f"; return; fi
  rm -f "$f"
  mkdir -p "$E/weights"
  curl -sSL -A "$UA" -o "$f.part" "https://drive.usercontent.google.com/download?id=$CKPT_ID&export=download&confirm=t"
  if [ "$(head -c 2 "$f.part")" != "PK" ]; then          # a torch checkpoint is a zip file; Google answers with HTML
    echo "checkpoint not fetched: $(grep -o '<title>[^<]*' "$f.part" | head -1)" >&2
    rm -f "$f.part"
    return 4
  fi
  mv "$f.part" "$f"
  sha256sum "$f" | tee "$E/weights/SHA256"
}

case "${1:-all}" in
  code) code ;; env) env_ ;; weights) weights ;;
  all) code; env_; weights ;;
  *) echo "usage: setup.sh code|env|weights|all" >&2; exit 2 ;;
esac
