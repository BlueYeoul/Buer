#!/bin/zsh
# Install or update Buer on a Mac with Apple silicon (macOS 14 or later).
#
#   curl -fsSL https://raw.githubusercontent.com/BlueYeoul/Buer/main/install.sh | zsh
#   ./install.sh                 from a checkout (builds from source) or an unpacked release
#
# By default it also downloads the weights Buer runs on (asking first in a terminal):
# Qwen4-35B-A3B-FP8 (57 GB), LFM3-VL-2B and d1-2B (7 GB, converted to 12 GB of Core AI bundles)
# and the voice models (3 GB). Small-memory Macs also prepare ~25 GiB of Q6 experts locally.
#
# Options:
#   --no-models     do not download weights (install.sh again later fetches them)
#   --image-models  also download Qwen-Image 2.1 for images and image editing (31 GB)
#   --yes           do not ask before downloading
#   --from-source   build even when a prebuilt release is available
#   --no-llm        skip the LLM engine (fastqwen)
#   --no-lfm        skip lfm (LFM3-VL and d1: the screen model, used by `buer discord setup`)
#   --no-service    do not start Buer at login (buer service install)
#
# What it does: installs `buer` (and the `buer-image` engine) into ~/.local/bin, the macOS helper
# into ~/Applications/Buer.app, the LLM engine fastqwen into ~/.buer/bin (the model scheduler
# starts it, and restarts it if it crashes) and lfm (LFM3-VL + d1) into ~/.local/bin, then
# installs the login agents so `buer daemon` (scheduled jobs and the model scheduler) and the
# Discord bot (once set up) keep running across reboots. Re-running updates everything in place.
# Nothing needs administrator rights.
set -euo pipefail

REPO=${BUER_REPO:-BlueYeoul/Buer}
bin=${BUER_BIN:-$HOME/.local/bin}
app=${BUER_APP:-$HOME/Applications/Buer.app}
src_dir=${BUER_SRC:-$HOME/.buer/src}
agents=${BUER_LAUNCH_AGENTS:-$HOME/Library/LaunchAgents}
from_source=0 service=1 models=1 image_models=0 llm=1 lfm=1 yes=0
for a in "$@"; do
  case $a in
    --from-source) from_source=1 ;;
    --no-service) service=0 ;;
    --models) models=1 ;;
    --no-models) models=0 ;;
    -y|--yes) yes=1 ;;
    --image-models) image_models=1 ;;
    --no-llm) llm=0 ;;
    --no-lfm) lfm=0 ;;
    -h|--help) sed -n '2,27p' "$0" 2>/dev/null || true; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

say() { print -P "%F{cyan}==>%f $*"; }
die() { print -P "%F{red}error:%f $*" >&2; exit 1; }
todo=()       # what is left for the user, printed at the end
later() { todo+=("$*"); print -P "%F{yellow}skipped:%f $*"; }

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

need_rust() {
  for d in "$(brew --prefix rustup 2>/dev/null || true)/bin" "$HOME/.cargo/bin"; do
    [[ -d $d ]] && export PATH="$d:$PATH"
  done
  if ! command -v cargo >/dev/null; then
    say "Installing Rust (rustup, into ~/.cargo; no administrator rights)"
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal >/dev/null
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
}

# Clone or update a repository of the same owner (gh when signed in: works while it is private).
get_repo() {  # get_repo OWNER/NAME BRANCH DIR
  mkdir -p "${3:h}"
  if [[ -d $3/.git ]]; then
    git -C "$3" fetch --quiet origin "$2" && git -C "$3" checkout --quiet "$2" && git -C "$3" merge --ff-only --quiet "origin/$2" \
      && git -C "$3" submodule update --init --recursive --quiet
  elif command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh repo clone "$1" "$3" -- --quiet --branch "$2" --recurse-submodules
  else
    GIT_TERMINAL_PROMPT=0 git clone --quiet --branch "$2" --recurse-submodules "https://github.com/$1.git" "$3"
  fi
}
deps=${BUER_DEPS:-$HOME/.buer/deps}

# The newest commit of a branch on GitHub (no clone needed).
remote_head() { GIT_TERMINAL_PROMPT=0 git ls-remote "https://github.com/$1.git" "refs/heads/$2" 2>/dev/null | cut -c1-40; }

# Ask before a big download; yes without a terminal (curl | zsh still has /dev/tty) or with --yes.
confirm() {
  (( yes )) && return 0
  [[ -r /dev/tty ]] || return 0
  local a
  print -Pn "%F{cyan}==>%f $* [Y/n] " >/dev/tty
  read -r a </dev/tty || return 0
  [[ $a != [Nn]* ]]
}

# The Hugging Face CLI, from Homebrew when it is missing.
need_hf() {
  command -v hf >/dev/null && return 0
  command -v brew >/dev/null || return 1
  say "Installing the Hugging Face CLI (Homebrew)"
  brew install --quiet hf >/dev/null 2>&1 && command -v hf >/dev/null
}

# Free space (GB) on the volume that holds $1 (or its nearest existing parent).
free_gb() {
  local d=$1
  while [[ ! -d $d ]]; do d=${d:h}; done
  df -g "$d" | awk 'NR==2 {print $4}'
}
need_space() {  # need_space GB DIR WHAT
  local f; f=$(free_gb "$2")
  (( f >= $1 )) || die "$3 needs about $1 GB free on the volume of $2 (there are $f GB)"
}

fetch_release() {
  local asset=buer-macos-arm64.tar.gz
  if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh release download --repo "$REPO" --pattern "$asset" --dir "$tmp" >/dev/null 2>&1 || return 1
  else
    curl -fsSL -o "$tmp/$asset" "https://github.com/$REPO/releases/latest/download/$asset" 2>/dev/null || return 1
  fi
  tar -xzf "$tmp/$asset" -C "$tmp" && [[ -f "$tmp/buer-macos-arm64/bin/buer" ]] || return 1
  # Only a release built from the current main: an older one would install older code.
  local head; head=$(remote_head "$REPO" main)
  if [[ -n $head && "$(cat "$tmp/buer-macos-arm64/COMMIT" 2>/dev/null)" != "$head" ]]; then
    say "The prebuilt release is older than main: building from source instead"
    return 1
  fi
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
  need_rust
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

# ---------------------------------------------------------------- what to download
fq_model=""
for d in "${FASTQWEN_MODEL:-}" "$HOME/.buer/models/Qwen4-35B-A3B-FP8" "$HOME/Models/Qwen4-35B-A3B-FP8"; do
  [[ -n $d && -f $d/config.json ]] && { fq_model=$d; break; }
done
lfm_src=${BUER_LFM_SRC:-$deps/lfm-harness}
lfm_have() { command -v lfm >/dev/null || [[ -x $bin/lfm ]]; }
voice_have() {
  { [[ -d $HOME/.buer/models/supertonic-3/onnx ]] || [[ -n $root && -d $root/models/supertonic-3/onnx ]]; } \
    && [[ -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--openai--whisper-large-v3-turbo/snapshots ]]
}
if (( models )); then
  want=() gb=0
  (( llm )) && [[ -z $fq_model ]] && { want+=("Qwen4-35B-A3B-FP8 57 GB"); (( gb += 57 )); }
  (( lfm )) && ! lfm_have && { want+=("LFM3-VL-2B + d1-2B 7 GB"); (( gb += 7 )); }
  voice_have || { want+=("voice models 3 GB"); (( gb += 3 )); }
  if (( ${#want} )); then
    if confirm "Download the model weights now: ${(j:, :)want} (about $gb GB in all)?"; then
      :
    else
      models=0
      later "model weights: run install.sh again when you want them (${(j:, :)want})"
    fi
  fi
fi

# ---------------------------------------------------------------- the LLM engine (fastqwen)
# Qwen4-35B-A3B-FP8 on Metal. The model scheduler (buer daemon) starts it with
# ~/.buer/bin/fastqwen, releases its deepest layers when memory is short, and restarts it if
# it crashes. BUER_FASTQWEN_SRC builds an existing checkout instead of cloning.
fq_bin=$HOME/.buer/bin/fastqwen
if (( llm )); then
  fq_src=${BUER_FASTQWEN_SRC:-$deps/fastqwen}
  if [[ -z ${BUER_FASTQWEN_SRC:-} ]]; then
    say "Getting fastqwen into $fq_src"
    get_repo "${BUER_FASTQWEN_REPO:-BlueYeoul/fastqwen}" "${BUER_FASTQWEN_BRANCH:-main}" "$fq_src" \
      || die "could not get fastqwen from GitHub (check the network and run install.sh again)"
  fi
  if ! command -v cmake >/dev/null && command -v brew >/dev/null; then
    say "Installing CMake (Homebrew), needed to build fastqwen"
    brew install --quiet cmake >/dev/null
  fi
  if ! command -v cmake >/dev/null; then
    later "fastqwen needs CMake: install it (https://cmake.org/download/) and run install.sh again"
  else
    xcode-select -p >/dev/null 2>&1 || die "the Xcode command line tools are needed: run  xcode-select --install  and try again"
    need_rust
    say "Building fastqwen"
    fq_build=$deps/fastqwen-build-q6
    fq_revision=""
    # The public main revision Buer is tested with: partial unload, Q4/Q6 experts, the multilingual head and LoRA
    # adapters (the bundled Q6 patch is only applied to older sources that lack weight_variants.cpp).
    if [[ -z ${BUER_FASTQWEN_SRC:-}${BUER_FASTQWEN_BRANCH:-}${BUER_FASTQWEN_REPO:-} ]]; then
      fq_revision=92974e113e2a3b0c9d75355ada0eb7e1c58a9ec7
    fi
    mkdir -p "$fq_build"
    zsh "${root:-$stage}/scripts/build-fastqwen.sh" "$fq_src" "$fq_build" "$fq_revision" >"$fq_build/build.log" 2>&1 \
      || { tail -30 "$fq_build/build.log" >&2; die "building fastqwen failed (log: $fq_build/build.log)"; }
    mkdir -p "${fq_bin:h}"
    if cmp -s "$fq_build/cmake/fastqwen" "$fq_bin"; then
      say "fastqwen is up to date ($fq_bin)"
    else
      install -m 755 "$fq_build/cmake/fastqwen" "$fq_bin.new" && mv -f "$fq_bin.new" "$fq_bin"
      say "Installed fastqwen into $fq_bin"
      pgrep -f "$fq_bin serve" >/dev/null && say "fastqwen is running the previous build: \`buer models unload qwen\` restarts it with this one"
    fi
  fi
  if [[ -z $fq_model ]] && (( models )); then
    fq_model=$HOME/.buer/models/Qwen4-35B-A3B-FP8
    need_space 60 "$fq_model" "Qwen4-35B-A3B-FP8"
    say "Downloading Qwen4-35B-A3B-FP8 (57 GB, resumable) into $fq_model"
    JOBS=8 "$fq_src/scripts/download.sh" "$fq_model" | grep --line-buffered -E "^(done|FAIL)" || true
    # Complete only when every file of the weight index is there.
    python3 -I -c 'import json,os,sys; d=sys.argv[1]; m=json.load(open(os.path.join(d,"model.safetensors.index.json")))["weight_map"]; sys.exit(any(not os.path.exists(os.path.join(d,f)) for f in set(m.values())))' "$fq_model" \
      || die "the Qwen download is incomplete: run install.sh again (it resumes)"
  fi
  if [[ -z $fq_model ]]; then
    (( models )) || later "Qwen4-35B-A3B-FP8 weights: run install.sh again (57 GB), or set FASTQWEN_MODEL to a copy you have"
  elif [[ -x $fq_bin ]]; then
    FASTQWEN_MODEL=$fq_model "$bin/buer" models prepare-qwen || die "could not prepare Qwen expert weights"
  fi
  if [[ -n $fq_model && -x $fq_bin && -f $HOME/.buer/models.json ]]; then
    # An existing setup: let the scheduler start (and restart) this fastqwen.
    if FASTQWEN_MODEL=$fq_model "$bin/buer" models manage qwen >/dev/null 2>&1; then
      say "qwen is now started by Buer's model scheduler"
      changed=1   # the running scheduler must read models.json again
    fi
  fi
fi

# ---------------------------------------------------------------- lfm (LFM3-VL + d1)
# The screen model: LFM3-VL-2B looks at windows and d1-2B finds buttons and picks actions.
# Buer uses it for screen questions and for `buer discord setup`. It needs macOS 27, the
# macOS 27 SDK and uv; the weights are converted to Core AI bundles on this Mac.
if (( lfm )); then
  if lfm_have; then
    say "lfm is installed ($(command -v lfm || echo $bin/lfm))"
  elif (( major < 27 )) || [[ "$(xcrun --sdk macosx --show-sdk-version 2>/dev/null | cut -d. -f1)" -lt 27 ]]; then
    later "lfm (LFM3-VL + d1) needs macOS 27 and Xcode 27"
  elif ! command -v uv >/dev/null && ! { command -v brew >/dev/null && say "Installing uv (Homebrew), needed to convert the lfm models" && brew install --quiet uv >/dev/null 2>&1; }; then
    later "lfm needs uv (https://docs.astral.sh/uv/) to convert its models: install it and run install.sh again"
  else
    got=1
    if [[ -z ${BUER_LFM_SRC:-} ]]; then
      say "Getting lfm into $lfm_src"
      get_repo "${BUER_LFM_REPO:-BlueYeoul/lfm-harness}" main "$lfm_src" || got=0
    fi
    vl=$lfm_src/packages/LFM3-VL-2B-CoreAI-8bit d1=$lfm_src/packages/d1-2B-CoreAI-8bit
    if (( ! got )); then
      later "lfm: could not get BlueYeoul/lfm-harness (a private repository: sign in with  gh auth login  and run install.sh again)"
    elif [[ ! -f $vl/metadata.json || ! -f $d1/metadata.json ]] && (( models )) && ! need_hf; then
      later "lfm models need the Hugging Face CLI (https://huggingface.co/docs/huggingface_hub/guides/cli): install it and run install.sh again"
    elif [[ ! -f $vl/metadata.json || ! -f $d1/metadata.json ]]; then
      if (( models )); then
        need_space 25 "$lfm_src" "LFM3-VL-2B and d1-2B"
        say "Downloading LFM3-VL-2B and d1-2B (7 GB) and converting them for Core AI (takes a while)"
        (cd "$lfm_src" && ./scripts/download-models.sh >/dev/null && ./scripts/build-models.sh)
      fi
    fi
    if (( got )) && [[ -f $vl/metadata.json && -f $d1/metadata.json ]]; then
      say "Building lfm"
      (cd "$lfm_src" && ./lfm-swift/build-window-app.sh >/dev/null)
      ln -sfn "$lfm_src/lfm-swift/bin/lfm" "$bin/lfm"
      say "Installed lfm into $bin"
    elif (( got && ! models )); then
      later "lfm models (LFM3-VL-2B, d1-2B, 7 GB): run install.sh again"
    fi
  fi
fi

# ---------------------------------------------------------------- voice and image models
if (( models )) && ! voice_have; then
  if need_hf; then
    say "Downloading voice models (3 GB)"
    hf download Supertone/supertonic-3 --local-dir "$HOME/.buer/models/supertonic-3" >/dev/null
    hf download openai/whisper-large-v3-turbo >/dev/null
  else
    later "voice models need the Hugging Face CLI: install it and run install.sh again"
  fi
fi
if (( image_models )) && ! need_hf; then
  later "Qwen-Image 2.1 needs the Hugging Face CLI: install it and run install.sh --image-models again"
elif (( image_models )); then
  need_space 35 "${HF_HOME:-$HOME/.cache/huggingface}" "Qwen-Image 2.1"
  say "Downloading Qwen-Image 2.1 (31 GB, resumable)"
  hf download Qwen/Qwen-Image-2.1 >/dev/null
  "$bin/buer" models enable qwen-image >/dev/null 2>&1 || true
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
if (( ${#todo} )); then
  print -P "\n%F{yellow}Not done yet:%f"
  for t in "${todo[@]}"; do print "  - $t"; done
fi
cat <<EOF

Next:
  buer setup            macOS permissions for Buer.app, approvals, writable folders
  buer discord setup    talk to Buer from Discord: qwen + d1 do the Developer Portal steps
  buer doctor           check the model server, helper and voice models
  buer                  chat
EOF
