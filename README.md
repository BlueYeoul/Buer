# Buer

Buer is a personal agent that runs on your Mac. It answers you by text or voice, runs scheduled jobs and works through tools: shell, files, code, Excel and GUI automation.

The agent loop follows the Deep Agents pattern:

- it plans with a todo list,
- it starts subagents for focused or repeated work,
- it keeps working notes in files.

The main model is a local OpenAI-compatible server (Qwen at `http://127.0.0.1:23546/v1` by default).

## Layout

| Path | Language | What it is |
|---|---|---|
| `crates/buer-kernels` | C, C++, Rust | NEON packed SGEMM, depthwise conv, layernorm, softmax, unary math |
| `crates/buer-onnx` | Rust | Protobuf reader and an ONNX interpreter (about 45 ops, constant folding, pre-packed weights) |
| `crates/buer-voice` | Rust | Supertonic-3 TTS and Whisper STT built on the two crates above; WAV I/O and resampling |
| `crates/buer-image` | Rust, Metal, Obj-C++ | `buer-image`: Krea 2 and Qwen-Image 2.1 image generation on the Apple GPU's matrix units (Metal 4 tensor ops) |
| `crates/buer-models` | Rust | Model scheduler (modeld): memory budget, leases, eviction, process and daemon backends, image jobs |
| `crates/buer-agent` | Rust | LLM client, agent loop, subagents, compaction, cron, journal, tools |
| `crates/buer-cli` | Rust | The `buer` command |
| `swift/BuerMac` | Swift | `buer-mac`: windows, accessibility tree, screenshots, input, OCR, microphone |

## Install

On a Mac with Apple silicon and macOS 14 or later:

```bash
curl -fsSL https://raw.githubusercontent.com/BlueYeoul/Buer/main/install.sh | zsh
```

While the repository is private, fetch the script through the GitHub CLI instead:

```bash
gh api repos/BlueYeoul/Buer/contents/install.sh -H "Accept: application/vnd.github.raw" | zsh
```

From a checkout, run `./install.sh`. It installs everything and downloads the weights Buer
runs on: Qwen4-35B-A3B-FP8 (57 GB), LFM3-VL-2B + d1-2B (7 GB) and the voice models (3 GB). In a
terminal it shows what it will download and asks first. `--no-models` skips the downloads,
`--yes` does not ask, and `--image-models` adds Qwen-Image 2.1 (31 GB). Downloads resume where
they stopped, so running it again finishes an interrupted install.

What the installer does:

- **Binaries:** it uses the prebuilt release (`buer-macos-arm64.tar.gz`) when it was built
  from main's newest commit (the release records its commit). Otherwise it builds from source and installs Rust with rustup if it is missing. Building
  needs the Xcode command line tools.
- **Placement:** `buer` goes in `~/.local/bin` and the macOS helper in
  `~/Applications/Buer.app`.
- **LLM engine:** fastqwen (a pinned `main` revision: partial unload, Q4/Q6 experts, the multilingual output head and LoRA adapters) is built into `~/.buer/bin/fastqwen`. Buer starts it with `--lm-head-fix`, and with `--lora ~/.buer/adapters/qwen` when that folder holds an adapter set (`adapter.json` + `.npy` factors, see fastqwen's README).
  CMake comes from Homebrew if it is missing. The model scheduler starts it, and restarts it
  if it crashes. Its source is in `~/.buer/deps/`. Qwen4-35B-A3B-FP8 goes into
  `~/.buer/models/` unless a copy is found (`$FASTQWEN_MODEL`, `~/Models/`). `--no-llm`
  skips it.
- **Screen model:** lfm (LFM3-VL-2B + d1-2B, from lfm-harness) goes in `~/.local/bin/lfm`. It
  needs macOS 27 and Xcode 27. uv and the Hugging Face CLI come from Homebrew if they are
  missing. Both models (7 GB) are converted to Core AI bundles on this Mac. lfm-harness is a
  private repository for now, so sign in first (`gh auth login`); otherwise the installer
  skips lfm and says so. `buer discord setup` uses it. `--no-lfm` skips it.
- **Space and leftovers:** each download checks the free space first. Anything the installer
  could not do is listed at the end with the command that finishes it.
- **Start at login:** `buer service install` keeps `buer daemon` (scheduled jobs, and the
  model scheduler that loads Qwen) and the Discord bot running across reboots and crashes.
  Add `--no-service` to skip it.
- **Voice models:** the Supertonic-3 TTS and Whisper STT weights are downloaded too. With
  `--no-models`, put Supertonic-3 in `~/.buer/models/supertonic-3`; Whisper comes from the Hugging Face
  cache (`openai/whisper-large-v3-turbo`).
- **Re-running** updates in place. An unchanged reinstall leaves the running service and the
  macOS permissions alone.

Run it again to update. `scripts/release.sh --publish` builds and uploads a release.

```bash
buer service status     # daemon and Discord bot: running?
buer service uninstall  # stop starting at login
```

Then grant the permissions and choose the approvals:

```bash
buer setup        # or /setup in chat
```

The screen lists:

- **macOS permissions:** Screen Recording, Accessibility and Microphone, each marked allowed or
  not. Enter asks macOS and opens the right pane of System Settings. You turn on "Buer" there,
  and the screen updates by itself.
- **Approvals:** whether risky shell commands and writes outside the allowed folders ask first
  or go ahead.
- **Writable folders:** the folders Buer writes to without asking. `+ PATH` adds one and
  `- NUMBER` removes one.

The permissions belong to **Buer.app**, not to the terminal. The helper runs with the calling
app's responsibility disclaimed, so one grant covers every terminal, `buer daemon`, cron and
Discord. The "Permissions of" row switches back to the terminal's permissions if you prefer
those. `install.sh` replaces Buer.app only when the helper changed, and macOS asks again after
that.

If the model scheduler is not running (after a reboot, say), the first model call starts it
in the background (`~/.buer/logs/modeld.log`), and it loads Qwen before answering.

Approval changes apply to running sessions at once. Unattended cron runs still refuse risky
commands whatever the setting. Check everything with:

```bash
buer doctor
```

## Use

```text
buer chat                 interactive (type / for the command menu, /help for keys)
buer "do something"       one task, then exit (--yes approves risky commands, --json)
buer voice                spoken conversation (needs microphone permission)
buer say "text" | buer listen
buer cron add NAME "every 30m" "PROMPT" [--speak]
buer cron list | rm ID | pause ID | resume ID | run ID
buer daemon               runs cron jobs; results go to ~/.buer/inbox and a notification
buer discord              Discord bot (see below)
buer tools                list the tools
```

In a terminal, `buer chat` is a full-screen-free TUI that streams each answer as rendered
markdown:

- **Input:** a line editor that handles Korean IME input and wide characters. History persists
  in `~/.buer/history.jsonl`, pastes stay one message, and Ctrl+J adds a new line.
- **Command menu:** typing `/` opens it; ↑↓ select and Tab completes.
- **Progress:** a spinner shows elapsed time and tokens while the model works.
- **Tools:** each call shows as a block with a three-line preview. Ctrl+O (or `/output`)
  shows the last output in full.
- **Turn summary:** steps, tool calls, context size and tokens generated.
- **Interrupting:** Ctrl+C stops a turn at once, even during a long prefill. The model
  request is dropped and a running command is killed. A second Ctrl+C quits.
- **Safety:** text from the model and from tools never reaches the terminal as control
  sequences.

Without a terminal (pipes), chat reads plain lines.

Settings live in `~/.buer/config.json`, and long-term memory lives in `~/.buer/MEMORY.md`. Commands that look risky ask for approval on the terminal, unless `buer setup` allows them. Unattended cron runs refuse them.

## Subagents

The main model can create a specialist at runtime with `define_subagent` and reuse it through `task`. Specialists are saved in `~/.buer/subagents.json`.

- **`fast` model:** the local LFM3-VL-2B behind the `lfm` daemon (`fast_model` in config, base URL `lfm:`). It is quick and can see images, so it suits narrow, repetitive steps with a few tools.
- **`main` model:** the configured main model, for steps that need judgement.

In a live run, Qwen defined a `msg-classifier` on the fast model and classified 8 customer messages through it, all correctly, in 41 s.

## Discord

```bash
buer discord setup               # qwen + d1 do the Developer Portal steps; --manual: you do
buer discord status              # bot name, invite link, running or not
buer discord start | stop        # run the bot in the background (logs/discord.log)
```

With lfm installed, `setup` does the portal work itself. lfm drives the browser: qwen plans
each step and d1 reads the screen (where a button is, whether a switch is on). The steps are
New Application → "Buer" → Create, then Bot → Message Content Intent → Save Changes, then
Reset Token → Copy. First you agree to Discord's developer terms in the terminal. You also
keep what needs you: logging in, a captcha, a password or 2FA code. When lfm cannot finish a
step, it says why, and you finish that step in the browser and press Enter. The copied token
goes from the clipboard into `~/.buer/discord_token` once Discord accepts it. lfm's reports
(which can contain screen text) are never printed or saved. Discord's API, not the model,
confirms each result.

Without lfm, or with `--manual`, `setup` opens the Developer Portal and takes the token
either typed hidden or from the clipboard, then checks it. It allows the application's owner (you) automatically, and waits
until Message Content Intent is on. Then it opens the invite page and starts the bot in the
background. The manual steps still work: `pbpaste | buer discord token`,
`buer discord allow <user ID>`, and `buer discord` in the foreground.

- **Owner only.** Buer acts only for allowed user IDs and refuses everyone else. In servers it answers when mentioned, or to every message in channels added with `@bot /free` in the channel itself (`/unfree` undoes it) or `buer discord free ID`. DMs always work. A message sent while Buer is still answering stops that answer, and the two are answered together.
- **One conversation per channel.** Each channel keeps its own session; `/new` starts over.
- **Approvals in the channel.** Risky commands are put to the owner in the channel; reply `yes` or `no` within 5 minutes.
- **Attachments.** Images go to the model. Other files are saved in the workspace for the agent to read.
- **Voice messages.** Voice messages and other audio attachments are transcribed with Whisper. A voice message is answered with text plus a Supertonic voice message: CoreAudio encodes the Opus, and Buer re-wraps it as Ogg.
- **Sending files.** `send_file` uploads files the agent made.
- **Cron results.** `buer discord notify <channel>` also posts scheduled-job results to that channel.

The bot needs the **Message Content** intent, which you turn on in the Developer Portal under Bot → Privileged Gateway Intents.

## Models and memory

`buer models` keeps every model Buer uses within one memory budget. These are the local LLM, the
lfm vision daemon, the voice engines and image models such as Qwen-Image or Krea. The
scheduler is modeld, and `buer daemon` runs it. You can also run it alone with
`buer models serve`.

For a managed Qwen server, installation and startup select Q6 routed experts when the model budget is below 40,000 MiB. With the default budget, a 48 GiB Mac uses Q6 and a 64 GiB Mac uses FP8. The selection uses installed memory and the configured budget. Existing `models.json` entries are evaluated on startup. An explicit `--bits` in the serve command takes precedence.

The first Q6 preparation needs about 25 GiB of disk space alongside the original checkpoint. Subsequent starts reuse completed shards. Below a 34,000 MiB budget, the compact launch profile streams experts from disk and defaults to an 8,192-token context and 128-token batches. It reserves at least 1 GiB for the expert cache and estimates 9 GiB for the rest of the engine. On small Macs the automatic budget reduces its app allowance to fit this 10 GiB profile while retaining the system reserve. An explicit model budget still applies. A running server picks up the profile on its next launch.

How it behaves:

- **Requests:** every model call holds a lease, and the model is loaded on demand. That
  covers an agent turn, the lfm GUI tools, speech, transcription and image jobs. A leased
  model is never unloaded.
- **Making room:** to fit a new model, modeld first unloads idle models. It picks the
  lowest `priority` first, then the least recently used. A request that still does not fit
  waits, and on timeout it names what is holding the memory.
- **Measured sizes:** `cost_mb` is only the estimate used before a load. Once a model is
  loaded, its measured size counts instead. The measurement is the larger of the process
  footprint and its resident size, so file-mapped weights (Core AI, mmap'd FP8) are counted.
- **Partial unload:** a model that supports it (fastqwen with `/admin/weights`) gives back only
  as much as is needed. Its deepest layers' weights are released while the first layers and
  every cache (KV, prefix) stay, and modeld stops it only if that is not enough. The next
  lease restores the layers, and fastqwen computes the resident layers while the rest is read
  back in. `buer models status` shows how much is released.
- **Idle and pressure:** models idle past `idle_secs` are unloaded. When system memory falls
  below `reserve_gb`, idle models are unloaded until it recovers.
- **Crashes:** a server Buer started that dies is noticed on the next check (every few
  seconds) and its memory is counted as free. A model meant to stay up (`idle_secs: 0` or
  `pinned`, like `qwen`) is started again right away, so the next message does not wait for
  a load. After 3 crashes in 10 minutes Buer stops restarting it by itself and says so in
  `buer models status` (it still starts on the next request). A server that is alive but slow
  to answer its health check (busy with a long prompt) is not taken for dead. fastqwen
  itself answers a failed GPU command buffer by resetting its engine and retrying the
  request once (then a 503), so a GPU error costs one request, not the server.
- **Process cleanup:** servers run in their own process group and are stopped together
  with their workers. If modeld restarts, it finds the servers it started before. When it
  exits (SIGINT, SIGTERM or SIGHUP), it stops them.
- **Image jobs:** for one-shot commands, modeld measures peak memory and warns when
  `cost_mb` is set too low.
- **Without modeld:** everything works as before, just unscheduled.

Model types in `~/.buer/models.json`:

| type | Buer starts and stops it | example |
|---|---|---|
| `builtin` | yes (inside modeld) | `tts`, `stt` |
| `lfm` | yes (warm-up / `unload` RPC) | `lfm` |
| `server` | yes (spawns `cmd`, waits for `health_url`) | an image or LLM server |
| `fastqwen` | releases layers; stops it only with `cmd` (`buer models manage qwen`) | `qwen` (fastqwen `partial-unload` build) |
| `external` | no: counted, never stopped | `qwen` (an older fastqwen, started by hand) |
| `command` | runs once per job | `mflux-generate-qwen …` |

`krea2` and `qwen-image` run Buer's own engine (below) and are enabled when their weights
are downloaded. To add another image model, use a `command` backend or copy `krea2` (server),
fill in the command or the server, then run `buer models enable NAME`. The agent then gets
a `generate_image` tool.

- **Commands:** `{prompt} {negative} {out} {width} {height} {steps} {seed}` in the
  arguments are filled in for each job.
- **Servers:** Buer posts
  `{prompt, negative_prompt, width, height, steps, seed, out}` to `{endpoint}/generate`,
  plus `images` (paths) for an edit; the size is then left out unless asked for.
  The server answers with `{"path": …}` or `{"image": base64 PNG}`.
- **Progress:** while a job runs, modeld polls `{endpoint}/progress` if the server has one
  (`buer-image` does: phase, step/steps, elapsed, eta). `buer models image` shows it on one
  line, e.g. `qwen-image · step 12/40 · 21 s · about 49 s left`. The chat UI shows it in
  its spinner, and the Discord bot says when the model is loading and how long the image
  will take. The estimate uses the pace of the steps after the first, plus the last
  image's decode time.
- **Cancelling:** a request whose client goes away (Ctrl+C, a restarted bot) is cancelled:
  it leaves the memory queue, a command job is stopped, and `buer-image` stops the image at
  its next step (`POST /cancel`) and stays loaded for the next one.

With fastqwen installed by `install.sh` (`~/.buer/bin/fastqwen` and its weights), Qwen is a
`fastqwen` model Buer starts itself. A fastqwen you started by hand is `external` by default,
so an image job can never free its memory. To let modeld stop Qwen when memory is needed and
restart it on the next turn (and after a crash), run `buer models manage qwen`. It copies the
exact command line of the running server, or uses the installed fastqwen when none runs.

Measured on this machine (64 GB): TTS 1.1 GB and loads in 79 ms; STT 4.7 GB in 277 ms; lfm
2.5 GB in 3.5 s; fastqwen 5.1 GB resident (its FP8 weights page in from the mmap).
Unloading the voice engines took modeld from 6.1 GB to 0.4 GB.

## Image engine (`buer-image`)

Krea 2 Turbo (a 12B single-stream DiT) and Qwen-Image 2.1 (a 20B DiT) run natively on the
GPU: no Python, no MLX.

```bash
hf download krea/Krea-2-Turbo                 # 33 GB
hf download Qwen/Qwen-Image-2.1               # 33 GB
buer models image "a cat under a red umbrella in a Seoul alley at night" --model krea2
buer models image "a capybara reading a newspaper in a Seoul café" --model qwen-image
buer-image krea2 --prompt "…" --size 1024x1024 --seed 42 --out cat.png        # one-shot
buer-image qwen-image --prompt "…" --size 1024x1024 --int8 --out capy.png     # 40 steps
buer-image serve --model krea2|qwen-image --port N [--int8]                   # what modeld runs
```

- **Kernels** (`crates/buer-image/src/kernels`, built into a metallib at compile time):
  - GEMM on the matrix units (`matmul2d`), 64×128 tiles, grouped rasterization: 32
    TFLOPS bf16 with fp32 accumulation, the measured ceiling for bf16 on this GPU.
  - Flash attention with grouped-query heads and the fused sigmoid output gate: 22 TFLOPS.
    Also causal (text encoder) and batched (text fusion) variants.
  - Fused modulated RMSNorm, q/k-norm + RoPE in place, SwiGLU, gated residual.
  - The VAE decoder's convolutions as implicit GEMMs over zero-padded pixel-major
    activations.
- **Model:**
  - Qwen3-VL text encoder with the 12 layer taps.
  - Text fusion, 28 DiT blocks, flow-matching Euler (8 steps).
  - The Wan-style VAE decoder. For one frame its causal 3D convolutions are exactly 2D.
  - The template's padding tokens are dropped rather than masked: equivalent, and cheaper.
  - A Qwen2 BPE tokenizer in Rust, identical to Hugging Face's on the tested prompts.
- **Checked against diffusers** at each stage (bf16, same latents):
  - text taps: cos 0.99993
  - text features: cos 0.99998
  - first velocity: cos 0.99997
  - VAE output: cos 0.99991
  - The images match visually.
- **Speed at 1024×1024** (4,096 image tokens):
  - 4.1 s per step, so 8 steps take about 34 s.
  - With `--int8` (on `krea2` or `serve`): 2.8 s per step.
    - The DiT's linear layers run int8 × int8 at the int8 matrix rate: 61 TOPS against
      32 TFLOPS for bf16. Weights are quantized per output channel at load, activations
      per token.
    - The DiT takes 12 GB instead of 25 GB.
    - First-step velocity against diffusers: cos 0.9993 (0.99997 in bf16). The images keep
      their composition and quality.
  - The text encoder takes 0.1 s and the VAE 0.5 s.
  - `buer-image serve` keeps everything resident, about 35 GB.
  - Loading reads about 33 GB of weights: 27 s here, from an external drive with part of
    it in the page cache. modeld starts the engine on demand and stops it when idle or when
    memory is needed.

### Qwen-Image 2.1

- **Model:**
  - Qwen3-VL-8B text encoder (last hidden state, system prompt dropped), residual stream
    rounded to bf16 like the reference: this is what keeps the huge first-token
    activations aligned (cos 0.998 → 0.9994).
  - 32 DiT blocks with one shared modulation, scale-only LayerNorms, tanh gates and 3-axis
    interleaved RoPE.
  - **Text keys and values are computed once per prompt.** Text tokens are modulated at
    t = 0 and attend causally to themselves only, so they never change during denoising.
    Each step runs only the image tokens, attending to the cached text K/V plus their own.
  - Flow-matching Euler, 40 steps, the 2.1 shift schedule with a 0.02 terminal sigma.
  - The Wan 2.2 VAE decoder (z 64, residual up-blocks with duplicate-upsample shortcuts,
    RGBA output; alpha is dropped when opaque).
- **Fused kernels:** residual + gate + LayerNorm + modulation + int8 quantization of the
  next GEMM's input in one pass per row; SwiGLU + int8 quantization likewise.
- **int8 GEMM epilogue:** the scaled result is written through a cooperative tensor store
  instead of scattered element writes: 58–62 TOPS (from about 45).
- **Attention** sits at about 17 TFLOPS for 32 heads × 4,160 keys. Larger tiles, 8
  simdgroups and a barrier-free variant were tried: the two short matmuls per key block are
  the limit.
- **Checked against diffusers** (512², 8 steps, same latents):
  - text features: cos 0.99935
  - first velocity: cos 0.99991 (int8: 0.9983)
  - final latents: cos 0.99981 (int8: 0.9976)
  - VAE: 0.999997 on the reference latents; on random latents our bf16 decode is closer
    to an fp32 decode than diffusers' bf16 one.
- **Speed at 1024×1024, 40 steps, `--int8`:** 1.7 s per step, about 70 s per image (text
  0.2 s, VAE 3.4 s). bf16: 2.5 s per step.
- **Memory:** 36 GB resident in `serve` (text encoder 14, DiT 21, VAE 0.6), 45 GB peak
  during a 1024² image. Command buffers are created inside autorelease pools, so the
  server does not grow across requests.

### Editing images (Qwen-Image 2.1)

Qwen-Image 2.1 also edits: give it one or more images and say what to change.

```bash
buer models image "make it a snowy winter night" --image lighthouse.png
buer-image qwen-image --image lighthouse.png --prompt "…" --int8 --out snow.png
```

The agent's `generate_image` takes `images` (file paths). On Discord, images you send are
saved under `workspace/discord/`, so "이 사진 밤으로 바꿔줘" ("make this photo night")
edits the photo. The agent can also edit an image it made earlier, by its path.

- **What the pipeline does:**
  - Each condition image is resized to an area of 1024² at its own aspect ratio, sides in
    multiples of 32, with PIL's Lanczos filter (our resampler matches PIL's byte for byte).
  - The text encoder's vision tower (a 27-block ViT) turns the image into one token per
    32×32 pixels. Those tokens take the image placeholders in the prompt, which uses 3D
    (t, h, w) interleaved RoPE. The ViT's DeepStack features are added to the language
    model's first three layers.
  - The VAE encoder turns the same image into latent tokens, one per 16×16 pixels (four
    per placeholder).
  - The DiT sees one sequence: text, then the condition image's latents, then the rest of
    the prompt, then the target image. Attention is block-causal: causal overall,
    bidirectional inside each image.
  - The output takes the last image's aspect ratio unless a size is given.
- **Caching:** everything before the target (prompt and condition latents) is computed
  once, at t = 0, and its keys and values are cached. Each step runs only the target
  tokens. The prefix runs segment by segment through the attention kernel's query offset.
- **Vision tower:** its heads are 72 wide. The qkv and output projections are laid out
  with each head zero-padded to 128 at load, so the same attention kernel runs it.
- **Checked against diffusers** (512², 4 steps, same latents):

  | stage | cos |
  |---|---|
  | resize | identical |
  | DeepStack features | 0.9999 / 0.9993 / 0.9979 |
  | vision tokens | 0.9976 |
  | text rows | 0.9992 |
  | VAE latents | 0.99982 |
  | first velocity | 0.99995 |
  | final latents | 0.99995 |
- **Speed at 1024², 40 steps, `--int8`:** 2.6 s per step, about 2 minutes. Each step
  attends to the condition image's 4,096 tokens as well. Encoding the image takes about
  4 s, including loading the vision tower and the VAE encoder on first use.

## Performance (Apple M5 Pro)

| | before | now |
|---|---|---|
| SGEMM 1500×1280×1280 | 1.55 TFLOP/s (NEON, 18 cores) | 1.87 TFLOP/s (SME2, 6 threads) |
| Supertonic denoise step | 180 ms | 85 ms |
| TTS real-time factor | 0.18 | 0.09 |
| Whisper turbo encode (30 s window) | 2.36 s | 1.6 s |
| Whisper decode | 12 ms/token | 8 ms/token |

The main changes behind these numbers:

- **SME2 GEMM:** an outer-product kernel accumulating in four ZA tiles.
- **Elementwise ops:** strided broadcasting that vectorizes.
- **Conv:** weights pre-packed at load.
- **GELU:** the written-out erf form is fused into one op.
- **Whisper attention:** heads and query blocks run in parallel, flash-style.
- **NEON `exp`.**
- **Whisper decoder:** a float16-weight GEMV.

`BUER_PROFILE=1` prints per-op timings, and `BUER_NO_SME=1` forces the NEON kernel.

## Verification

The engine and agent have been verified as follows:

- **ONNX interpreter:** matches onnxruntime on all four Supertonic graphs (worst relative error 1.5e-6).
- **TTS:** matches the reference SDK with identical noise (SNR 89.9 dB after the optimizations).
- **Whisper:** matches HF transformers. Logits agree to within 5e-6, and the transcripts are identical for small (English) and large-v3-turbo (Korean).
- **Tests:** `cargo test --release` runs the kernel, voice, agent and scripted-loop tests. One of them drives `buer discord` end to end against a fixture gateway, REST API and scripted model.
- **Scheduler:** the `buer-models` tests cover eviction order, priorities, waiting and
  timeouts, pinned and external models, failed loads, and memory pressure. They also check
  that concurrent use stays within the budget. The process tests use real servers, each
  holding N MB: start, measure, evict, crash detection, adoption, process-group stop and
  restart recovery. The modeld test runs the socket protocol end to end, including LLM
  leases by endpoint and image jobs through a command and a server. The ignored `live`
  tests run against the real lfm daemon and fastqwen.
- **Live Discord test:** `cargo test --release -p buer-cli --test discord -- --ignored` runs the same path with the real local model.
- **Reference scripts:** the Python scripts in `tests/reference` regenerate the reference data.
