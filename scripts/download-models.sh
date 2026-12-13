#!/usr/bin/env bash
# Downloads Qwen4-35B-A3B (Q4_K_M), its vision projector and the MTP draft head from
# https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF into <dir>/qwen4, resuming and retrying on
# an unstable connection, and checks every file's SHA256.
#   ./scripts/download-models.sh ./models
set -u
DIR="${1:-./models}/qwen4"
B=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main
mkdir -p "$DIR" && cd "$DIR" || exit 1
fail=0
while read -r sha f; do
  for t in $(seq 1 200); do
    curl -fL --http1.1 -C - --retry 5 --retry-delay 10 --speed-limit 20000 --speed-time 60 -o "$f" "$B/$f" && break
    echo "$(date '+%F %T') retry $t: $f"; sleep 30
  done
  echo "$sha  $f" | sha256sum -c - || { echo "CHECKSUM FAILED: $f (delete it and run again)"; fail=1; }
done <<'L'
3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634 Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7 Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491 mmproj-Qwen4-35B-A3B-Q8_0.gguf
a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57 mtp-Qwen4-35B-A3B-Q4_0.gguf
L
[ $fail = 0 ] && echo "All files downloaded and verified in $DIR"
exit $fail
