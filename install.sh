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
# The helper lives in Buer.app so macOS permissions (Screen Recording, Accessibility,
# Microphone) belong to "Buer" wherever it runs. The app is replaced only when the helper
# changed: a new binary means macOS asks for the permissions again (`buer setup`).
app=${BUER_APP:-$HOME/Applications/Buer.app}
new=target/swift/release/buer-mac
stamp=$(cat "$new" swift/BuerMac/Info.plist | shasum -a 256 | cut -c1-64)
if [[ "$(cat "$app/Contents/Resources/build.sha256" 2>/dev/null)" != "$stamp" ]]; then
  mkdir -p "$app/Contents/MacOS"
  install -m 644 swift/BuerMac/Info.plist "$app/Contents/Info.plist"
  install -m 755 "$new" "$app/Contents/MacOS/buer-mac"
  mkdir -p "$app/Contents/Resources" && echo "$stamp" > "$app/Contents/Resources/build.sha256"
  codesign --force --sign - --identifier dev.buer.mac "$app" >/dev/null
  echo "Updated $app (macOS may ask for its permissions again: buer setup)"
fi
rm -f "$bin/buer-mac"
ln -s "$app/Contents/MacOS/buer-mac" "$bin/buer-mac"

if [[ ! -d models/supertonic-3 ]]; then
  echo "TTS weights missing: hf download Supertone/supertonic-3 --local-dir $root/models/supertonic-3"
fi
echo "Installed buer and buer-mac to $bin. Run: buer doctor"
