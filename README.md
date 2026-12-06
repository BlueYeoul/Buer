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
buer tools                list the tools
```

Settings live in `~/.buer/config.json`, and long-term memory lives in `~/.buer/MEMORY.md`. Commands that look risky ask for approval on the terminal. Unattended cron runs refuse them.

## Verification

The engine and agent have been verified as follows:

- **ONNX interpreter:** matches onnxruntime on all four Supertonic graphs (worst relative error 1.5e-6).
- **TTS:** matches the reference SDK with identical noise (SNR 87.9 dB).
- **Whisper:** matches HF transformers. Logits agree to within 5e-6, and the transcripts are identical for small (English) and large-v3-turbo (Korean).
- **Tests:** `cargo test --release` runs kernel, voice, agent and scripted-loop tests.
- **Reference scripts:** the Python scripts in `tests/reference` regenerate the reference data.
