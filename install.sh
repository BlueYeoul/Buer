#!/bin/zsh
# Build Buer and install `buer` and its macOS helper `buer-mac` into ~/.local/bin.
set -euo pipefail
root=${0:A:h}
bin=${BUER_BIN:-$HOME/.local/bin}
export PATH="$(brew --prefix rustup 2>/dev/null)/bin:$PATH"

cd "$root"
cargo build --release -p buer-cli
mkdir -p target/swift-tmp
TMPDIR="$root/target/swift-tmp/" swift build -c release \
  --package-path swift/BuerMac --scratch-path "$root/target/swift"

mkdir -p "$bin"
install -m 755 target/release/buer "$bin/buer"
install -m 755 target/swift/release/buer-mac "$bin/buer-mac"

if [[ ! -d models/supertonic-3 ]]; then
  echo "TTS weights missing: hf download Supertone/supertonic-3 --local-dir $root/models/supertonic-3"
fi
echo "Installed buer and buer-mac to $bin. Run: buer doctor"
