#!/usr/bin/env bash
# Baixa os modelos ONNX do OpenCV Zoo (via LFS: o link normal do GitHub traz só o ponteiro).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models
BASE=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
for m in face_detection_yunet/face_detection_yunet_2023mar.onnx \
         face_recognition_sface/face_recognition_sface_2021dec.onnx; do
  f="models/$(basename "$m")"
  [ -s "$f" ] && [ "$(stat -c%s "$f")" -gt 10000 ] && { echo "ok  $f"; continue; }
  curl -fsSL -o "$f" "$BASE/$m"
  echo "baixado $f ($(stat -c%s "$f") bytes)"
done
