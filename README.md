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
| `crates/buer-agent` | Rust | LLM client, agent loop, subagents, compaction, cron, journal, tools |
| `crates/buer-cli` | Rust | The `buer` command |
| `swift/BuerMac` | Swift | `buer-mac`: windows, accessibility tree, screenshots, input, OCR, microphone |

## Install

```bash
./install.sh
```

The script installs `buer` and `buer-mac` into `~/.local/bin`. The Supertonic-3 weights go in `models/supertonic-3` (`hf download Supertone/supertonic-3`). Whisper weights come from the Hugging Face cache (`openai/whisper-large-v3-turbo`).

Check the setup with:

```bash
buer doctor
```

## Use

```text
buer chat                 interactive; /todos /speak /listen /new /exit
buer "do something"       one task, then exit (--yes approves risky commands, --json)
buer voice                spoken conversation (needs microphone permission)
buer say "text" | buer listen
buer cron add NAME "every 30m" "PROMPT" [--speak]
buer cron list | rm ID | pause ID | resume ID | run ID
buer daemon               runs cron jobs; results go to ~/.buer/inbox and a notification
buer discord              Discord bot (see below)
buer tools                list the tools
```

Settings live in `~/.buer/config.json`, and long-term memory lives in `~/.buer/MEMORY.md`. Commands that look risky ask for approval on the terminal. Unattended cron runs refuse them.

## Subagents

The main model can create a specialist at runtime with `define_subagent` and reuse it through `task`. Specialists are saved in `~/.buer/subagents.json`.

- **`fast` model:** the local LFM3-VL-2B behind the `lfm` daemon (`fast_model` in config, base URL `lfm:`). It is quick and can see images, so it suits narrow, repetitive steps with a few tools.
- **`main` model:** the configured main model, for steps that need judgement.

In a live run, Qwen defined a `msg-classifier` on the fast model and classified 8 customer messages through it, all correctly, in 41 s.

## Discord

```bash
pbpaste | buer discord token     # bot token → ~/.buer/discord_token (mode 600)
buer discord allow <your user ID>
buer discord status              # bot name and invite link
buer discord                     # run the bot
```

- **Owner only.** Buer acts only for allowed user IDs and refuses everyone else. In servers it answers when mentioned, or anywhere in channels added with `buer discord free`. DMs always work.
- **One conversation per channel.** Each channel keeps its own session; `/new` starts over.
- **Approvals in the channel.** Risky commands are put to the owner in the channel; reply `yes` or `no` within 5 minutes.
- **Attachments.** Images go to the model. Other files are saved in the workspace for the agent to read.
- **Voice messages.** Voice messages and other audio attachments are transcribed with Whisper. A voice message is answered with text plus a Supertonic voice message: CoreAudio encodes the Opus, and Buer re-wraps it as Ogg.
- **Sending files.** `send_file` uploads files the agent made.
- **Cron results.** `buer discord notify <channel>` also posts scheduled-job results to that channel.

The bot needs the **Message Content** intent, which you turn on in the Developer Portal under Bot → Privileged Gateway Intents.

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
- **Live Discord test:** `cargo test --release -p buer-cli --test discord -- --ignored` runs the same path with the real local model.
- **Reference scripts:** the Python scripts in `tests/reference` regenerate the reference data.
