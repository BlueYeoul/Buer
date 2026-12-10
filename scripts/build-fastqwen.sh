#!/bin/zsh
# Build the scheduler-compatible engine with Buer's bundled Q4/Q6 source patch.
# Args: FastQwen checkout, build directory, optional pinned source revision.
set -euo pipefail
src=${1:A}
build=${2:A}
revision=${3:-}
patch=${0:A:h:h}/patches/fastqwen-expert-quant.patch
mkdir -p "$build"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ -n $revision ]]; then
  git -C "$src" archive "$revision" cpp metal rust | tar -x -C "$tmp"
else
  # Include local source edits when BUER_FASTQWEN_SRC was supplied.
  rsync -a --exclude=build --exclude=target --exclude='._*' "$src/cpp" "$src/metal" "$src/rust" "$tmp/"
fi
if [[ ! -f $tmp/cpp/src/weight_variants.cpp ]]; then
  (cd "$tmp" && git apply --no-index "$patch")
fi
# Stable source paths let CMake and Cargo reuse their builds on the next install.
mkdir -p "$build/source"
rsync -ac --delete --exclude=target "$tmp/" "$build/source/"
cmake -S "$build/source/cpp" -B "$build/cmake" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build/cmake" --target fastqwen -j "$(sysctl -n hw.ncpu)"
help=$("$build/cmake/fastqwen" --help)
[[ $help == *'--bits 4|6'* && $help == *'--pin-weights'* && $help == *'--lora DIR'* ]] || {
  print -u2 "FastQwen must support expert quantization, partial weight unloading and LoRA adapters"
  exit 1
}
