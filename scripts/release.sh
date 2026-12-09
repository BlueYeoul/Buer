#!/bin/zsh
# Build the prebuilt package that install.sh downloads, and publish it as a GitHub release.
#   scripts/release.sh            build dist/buer-macos-arm64.tar.gz
#   scripts/release.sh --publish  also create the release v<version> on GitHub (needs gh)
set -euo pipefail
root=${0:A:h:h}
cd "$root"
export PATH="$(brew --prefix rustup 2>/dev/null || true)/bin:$HOME/.cargo/bin:$PATH"
version=$(sed -n 's/^version *= *"\(.*\)"/\1/p' crates/buer-cli/Cargo.toml | head -1)
[[ -n $version ]] || version=$(sed -n 's/^version *= *"\(.*\)"/\1/p' Cargo.toml | head -1)

cargo build --release -p buer-cli -p buer-image --quiet
mkdir -p target/swift-tmp
TMPDIR="$root/target/swift-tmp/" swift build -c release --package-path swift/BuerMac --scratch-path "$root/target/swift" >/dev/null

# Stage on the internal disk: external (exFAT) volumes add AppleDouble ._ files.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
out=$work/buer-macos-arm64
rm -rf dist && mkdir -p dist "$out/bin"
cp target/release/buer target/release/buer-image target/swift/release/buer-mac "$out/bin/"
for b in buer buer-image; do
  strip -x "$out/bin/$b" 2>/dev/null || true
  codesign --force --sign - "$out/bin/$b" >/dev/null 2>&1
done
cp swift/BuerMac/Info.plist install.sh README.md "$out/"
mkdir -p "$out/scripts" "$out/patches"
cp scripts/build-fastqwen.sh "$out/scripts/"
cp patches/fastqwen-expert-quant.patch patches/FastQwen-LICENSE "$out/patches/"
echo "$version" > "$out/VERSION"
# install.sh uses a release only when this is main's newest commit.
git rev-parse HEAD > "$out/COMMIT"
COPYFILE_DISABLE=1 tar -czf "$work/buer-macos-arm64.tar.gz" -C "$work" buer-macos-arm64
cp "$work/buer-macos-arm64.tar.gz" dist/
shasum -a 256 dist/buer-macos-arm64.tar.gz | tee dist/buer-macos-arm64.tar.gz.sha256
echo "built dist/buer-macos-arm64.tar.gz (buer $version, $(du -h dist/buer-macos-arm64.tar.gz | cut -f1))"

if [[ ${1:-} == --publish ]]; then
  [[ -z $(git status --porcelain) ]] || { echo "commit first: the release must match a pushed commit" >&2; exit 1; }
  git fetch --quiet origin main
  [[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]] || { echo "push first: HEAD is not origin/main" >&2; exit 1; }
  tag=v$version
  repo=$(gh repo view --json nameWithOwner -q .nameWithOwner)
  if gh release view "$tag" >/dev/null 2>&1; then
    gh release upload "$tag" dist/buer-macos-arm64.tar.gz dist/buer-macos-arm64.tar.gz.sha256 --clobber
  else
    gh release create "$tag" dist/buer-macos-arm64.tar.gz dist/buer-macos-arm64.tar.gz.sha256 \
      --title "Buer $version" --notes "Prebuilt for macOS 14+ on Apple silicon. Install or update: curl -fsSL https://raw.githubusercontent.com/$repo/main/install.sh | zsh"
  fi
  echo "published $tag"
fi
