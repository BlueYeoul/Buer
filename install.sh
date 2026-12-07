#!/bin/zsh
# Install or update Buer on a Mac with Apple silicon (macOS 14 or later).
#
#   curl -fsSL https://raw.githubusercontent.com/BlueYeoul/Buer/main/install.sh | zsh
#   ./install.sh                 from a checkout (builds from source) or an unpacked release
#
# Options:
#   --from-source   build even when a prebuilt release is available
#   --no-service    do not start Buer at login (buer service install)
#   --models        also download the voice models (Supertonic-3 TTS, Whisper STT; about 3 GB)
#
# What it does: installs `buer` (and the `buer-image` engine) into ~/.local/bin and the macOS helper into
# ~/Applications/Buer.app, then installs the login agents so `buer daemon` (scheduled jobs and
# the model scheduler) and the Discord bot (once set up) keep running across reboots.
# Nothing needs administrator rights.
set -euo pipefail

REPO=${BUER_REPO:-BlueYeoul/Buer}
bin=${BUER_BIN:-$HOME/.local/bin}
app=${BUER_APP:-$HOME/Applications/Buer.app}
src_dir=${BUER_SRC:-$HOME/.buer/src}
agents=${BUER_LAUNCH_AGENTS:-$HOME/Library/LaunchAgents}
from_source=0 service=1 models=0
for a in "$@"; do
  case $a in
    --from-source) from_source=1 ;;
    --no-service) service=0 ;;
    --models) models=1 ;;
    -h|--help) sed -n '2,15p' "$0" 2>/dev/null || true; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

say() { print -P "%F{cyan}==>%f $*"; }
die() { print -P "%F{red}error:%f $*" >&2; exit 1; }

[[ $(uname -s) == Darwin ]] || die "Buer runs on macOS only"
[[ $(uname -m) == arm64 ]] || die "Buer needs Apple silicon (arm64)"
major=$(sw_vers -productVersion | cut -d. -f1)
(( major >= 14 )) || die "Buer needs macOS 14 or later (this is $(sw_vers -productVersion))"

# ---------------------------------------------------------------- where the files come from
here=${0:A:h}
stage=""      # a directory with bin/buer, bin/buer-mac and Info.plist
root=""       # a source checkout

if [[ -f "$here/bin/buer" && -f "$here/Info.plist" ]]; then
  stage=$here                                   # an unpacked release
elif [[ -f "$here/Cargo.toml" && -d "$here/crates/buer-cli" ]]; then
  root=$here                                    # a checkout
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fetch_release() {
  local asset=buer-macos-arm64.tar.gz
  if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh release download --repo "$REPO" --pattern "$asset" --dir "$tmp" >/dev/null 2>&1 || return 1
  else
    curl -fsSL -o "$tmp/$asset" "https://github.com/$REPO/releases/latest/download/$asset" 2>/dev/null || return 1
  fi
  tar -xzf "$tmp/$asset" -C "$tmp" && [[ -f "$tmp/buer-macos-arm64/bin/buer" ]]
}

if [[ -z $stage && -z $root ]]; then
  if (( ! from_source )) && fetch_release; then
    say "Using the prebuilt release"
    stage=$tmp/buer-macos-arm64
  else
    say "Getting the source into $src_dir"
    if [[ -d $src_dir/.git ]]; then
      git -C "$src_dir" pull --ff-only --quiet
    elif command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
      gh repo clone "$REPO" "$src_dir" -- --quiet
    else
      git clone --quiet "https://github.com/$REPO.git" "$src_dir"
    fi
    root=$src_dir
  fi
fi

# ---------------------------------------------------------------- build from source
if [[ -n $root ]]; then
  xcode-select -p >/dev/null 2>&1 || die "the Xcode command line tools are needed: run  xcode-select --install  and try again"
  for d in "$(brew --prefix rustup 2>/dev/null || true)/bin" "$HOME/.cargo/bin"; do
    [[ -d $d ]] && export PATH="$d:$PATH"
  done
  if ! command -v cargo >/dev/null; then
    say "Installing Rust (rustup, into ~/.cargo; no administrator rights)"
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal >/dev/null
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  say "Building Buer (the first build takes a few minutes)"
  (cd "$root" && cargo build --release -p buer-cli -p buer-image --quiet)
  mkdir -p "$root/target/swift-tmp"
  (cd "$root" && TMPDIR="$root/target/swift-tmp/" swift build -c release --package-path swift/BuerMac --scratch-path "$root/target/swift" >/dev/null)
  stage=$tmp/stage
  mkdir -p "$stage/bin"
  cp "$root/target/release/buer" "$stage/bin/buer"
  cp "$root/target/release/buer-image" "$stage/bin/buer-image"
  cp "$root/target/swift/release/buer-mac" "$stage/bin/buer-mac"
  cp "$root/swift/BuerMac/Info.plist" "$stage/Info.plist"
fi

# ---------------------------------------------------------------- install
mkdir -p "$bin"
old=$(shasum -a 256 "$bin/buer" 2>/dev/null | cut -c1-64 || true)
install -m 755 "$stage/bin/buer" "$bin/buer.new" && mv -f "$bin/buer.new" "$bin/buer"
xattr -d com.apple.quarantine "$bin/buer" 2>/dev/null || true
# The image engine (Krea 2 on Metal), started by the model scheduler on demand.
if [[ -f "$stage/bin/buer-image" ]]; then
  install -m 755 "$stage/bin/buer-image" "$bin/buer-image.new" && mv -f "$bin/buer-image.new" "$bin/buer-image"
  xattr -d com.apple.quarantine "$bin/buer-image" 2>/dev/null || true
fi
changed=0
[[ $old != $(shasum -a 256 "$bin/buer" | cut -c1-64) ]] && changed=1

# The helper lives in Buer.app so macOS permissions (Screen Recording, Accessibility,
# Microphone) belong to "Buer" wherever it runs. The app is replaced only when the helper
# changed: a new binary means macOS asks for the permissions again (`buer setup`).
stamp=$(cat "$stage/bin/buer-mac" "$stage/Info.plist" | shasum -a 256 | cut -c1-64)
if [[ "$(cat "$app/Contents/Resources/build.sha256" 2>/dev/null)" != "$stamp" ]]; then
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  install -m 644 "$stage/Info.plist" "$app/Contents/Info.plist"
  install -m 755 "$stage/bin/buer-mac" "$app/Contents/MacOS/buer-mac"
  echo "$stamp" > "$app/Contents/Resources/build.sha256"
  codesign --force --sign - --identifier dev.buer.mac "$app" >/dev/null 2>&1
  xattr -dr com.apple.quarantine "$app" 2>/dev/null || true
  say "Updated $app (macOS may ask for its permissions again: buer setup)"
fi
rm -f "$bin/buer-mac"
ln -s "$app/Contents/MacOS/buer-mac" "$bin/buer-mac"
say "Installed $("$bin/buer" --version) into $bin"

# ---------------------------------------------------------------- voice models (optional)
if (( models )); then
  command -v hf >/dev/null || die "--models needs the Hugging Face CLI: brew install huggingface-cli"
  say "Downloading voice models"
  hf download Supertone/supertonic-3 --local-dir "$HOME/.buer/models/supertonic-3" >/dev/null
  hf download openai/whisper-large-v3-turbo >/dev/null
fi

# ---------------------------------------------------------------- start at login
# (Re)load the agents when they are new or the binary changed; an unchanged reinstall leaves
# the running daemon (and the model it has loaded) alone.
if (( service )); then
  if [[ ! -f $agents/dev.buer.daemon.plist ]] || (( changed )) || ! launchctl print "gui/$(id -u)/dev.buer.daemon" >/dev/null 2>&1; then
    "$bin/buer" service install
  else
    say "Login agents already installed (buer service status)"
  fi
elif [[ -f $agents/dev.buer.daemon.plist ]] && (( changed )); then
  "$bin/buer" service restart
fi

case ":$PATH:" in
  *":$bin:"*) ;;
  *) print -P "\n%F{yellow}Add $bin to your PATH:%f  echo 'export PATH=\"$bin:\$PATH\"' >> ~/.zshrc" ;;
esac
cat <<EOF

Next:
  buer setup            macOS permissions for Buer.app, approvals, writable folders
  buer discord setup    talk to Buer from Discord (starts with the service)
  buer doctor           check the model server, helper and voice models
  buer                  chat
EOF
