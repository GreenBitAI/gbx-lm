<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gbx-banner-dark.png">
  <img alt="gbx: fast local inference for low-bit LLMs" src="assets/gbx-banner-light.png" width="100%">
</picture>

> **Note:** the source code in this repository is an older version and is no
> longer where gbx-lm is developed. gbx-lm now ships as a signed binary, and
> the binary is the reference: use the [latest release](https://github.com/GreenBitAI/gbx-lm/releases/latest)
> rather than installing from this source.

gbx-lm is a local inference server for Apple Silicon Macs and, from v0.8.1,
the NVIDIA DGX Spark. It runs GreenBitAI's models -- including builds that page
their experts from disk and ship their own draft heads for speculative
decoding -- as well as MLX models
from [mlx-community](https://huggingface.co/mlx-community), and serves them
behind the APIs that existing tools already speak: OpenAI's Chat Completions
and Responses, and Anthropic's Messages -- and, from v0.8.5, OpenAI's
speech route for text to speech.

## What's new in v0.8.10

- **Qwen4-35B-A3B drafts faster**: with its draft head on, prose now writes
  faster than without it at every context length -- 138 tokens/s on a Mac
  Studio (M3 Ultra), and 149 after a 7,000-token prompt.
- **Lighter million-token sessions**: past 128k tokens Qwen4's session cache
  keeps its indexer at 8 bits, so 1M tokens take about 8 GiB.
- **The DGX Spark starts in seconds**: after the first run, its compiled
  kernels are kept on disk and a model warms up in about 5 seconds.
- **Video without ffmpeg on a Mac**: mp4 and mov are decoded with macOS's own
  frameworks, and `gbx_lm generate` takes `--video`.

Earlier versions: see the [releases](https://github.com/GreenBitAI/gbx-lm/releases).

## Requirements

**Mac**

| | |
| --- | --- |
| macOS | **15.0 or later** |
| chip | **Apple Silicon** (arm64). There is no Intel build. |
| Python | none -- the binary carries what it needs |

**Linux** (from v0.8.1)

| | |
| --- | --- |
| machine | **NVIDIA DGX Spark** (GB10). Other Linux machines are not supported yet. |
| system | arm64, glibc 2.39 or later (DGX OS / Ubuntu 24.04) |
| driver | an NVIDIA driver with CUDA 13 support. No CUDA toolkit is needed: the binary carries the CUDA libraries it uses. |
| Python | none |

## Install

```bash
# upgrading? clear the previous version's unpack directory first
rm -rf ~/.libra/cache/onefile/gbx_lm

# on Linux (DGX Spark), use gbx_lm-linux-arm64.tar.gz in place of gbx_lm-darwin-arm64.tar.gz
curl -fL -o gbx_lm-darwin-arm64.tar.gz 'https://github.com/GreenBitAI/gbx-lm/releases/latest/download/gbx_lm-darwin-arm64.tar.gz' \
  && tar -xzf gbx_lm-darwin-arm64.tar.gz gbx_lm \
  && mkdir -p "$HOME/.local/bin" \
  && mv gbx_lm "$HOME/.local/bin/gbx_lm" \
  && chmod +x "$HOME/.local/bin/gbx_lm"

gbx_lm -h
```

The Mac build is signed with a Developer ID and notarised, so macOS runs it
without the usual detour for a downloaded binary.

**`command not found`** -- `$HOME/.local/bin` is not on your `PATH`:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc     # zsh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bash_profile && source ~/.bash_profile   # bash
```

**`Killed: 9`** (Mac) -- a previous version's files are still in the unpack
directory, and macOS refuses to mix two builds. Run the `rm -rf` line above, then try again.

## Run

```bash
gbx_lm --model GreenBitAI/Qwen4-35B-A3B-4bit-paged
```

That serves the model on port **11688**, the default; `--port` picks another.
The weights download on first use into `~/.libra/cache/models`. Set `HF_HOME` to
put them elsewhere, and `HF_TOKEN` if you meet the Hub's rate limits for
anonymous downloads.

```bash
curl http://127.0.0.1:11688/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GreenBitAI/Qwen4-35B-A3B-4bit-paged","messages":[{"role":"user","content":"Hello"}]}'
```

The server listens on every network interface (`0.0.0.0`) unless told
otherwise, so other machines on your network can reach it. To keep it to this
machine, add `--host 127.0.0.1`.

`gbx_lm -h` lists every option. The ones most often wanted:

| option | what it does |
| --- | --- |
| `--model` | the model to serve: a Hugging Face repo id or a local path |
| `--model_list` | several models at once, chosen per request by the `model` field |
| `--host` / `--port` | where to listen (default `0.0.0.0:11688`) |
| `--max_kv_size` | cap on the context kept in memory; sized from the machine's RAM if not given |
| `--prefill_step_size` | tokens per prefill step; lower uses less memory; sized from RAM if not given |
| `--log-level` | `TRACE` to `CRITICAL` (default `INFO`) |

### Large models on a Mac

A model of a few hundred GB, such as DeepSeek-V4.1 on a 512 GB Mac, needs macOS
to keep its memory wired, or decode can drop below 1 tok/s with the GPU idle.
From v0.8.7 the server sets MLX's wired limit itself, to macOS's recommended
working set (464 GiB on a 512 GB Mac). To keep more than that -- and on v0.8.6
and earlier, which do not ask for it -- raise the system's limits before starting
the server (values for 512 GB; they last until a reboot):

```bash
sudo sysctl iogpu.wired_limit_mb=499712 iogpu.wired_lwm_mb=393216 iogpu.disable_wired_collector=1
```

Our published numbers are measured with these settings. Linux (DGX Spark) needs
neither.

## Command line

From `gbx_lm` v0.7.1, the binary also runs a model without a server, as a
subcommand -- one prompt, or an interactive chat:

```bash
gbx_lm generate --model GreenBitAI/Qwen4-35B-A3B-4bit-paged --prompt "Hello" --max-tokens 2048
gbx_lm chat --model GreenBitAI/Qwen4-35B-A3B-4bit-paged --max-tokens 2048
```

Keep `--max-tokens` generous: the default is 100 for `generate` and 256 for
`chat`, and these models reason before they answer, which counts against it.
`gbx_lm generate -h` and `gbx_lm chat -h` list the other options, and each model's
draft-head switch below works here as it does for the server. Anything else on
the command line starts the server; an older binary takes `generate` for a
server option and stops, so upgrade first.

## Models

### GreenBitAI builds

Each has a model card with its measurements and the details that are particular
to it. All ten carry a draft head -- in `mtp/`, or `mtp.safetensors` for
Inkling-2-Mini. It is off unless its switch is set, except two: Qwen4-35B-A3B's,
on by default on a Mac and the DGX Spark (`GBX_QWEN4_MTP=off` turns it off), and
Inkling-2-Mini's, on by default on an M1-M3 Max or Ultra Mac that holds the model whole.

| model | draft head switch | context |
| --- | --- | --- |
| [Qwen4-35B-A3B-4bit-paged](https://huggingface.co/GreenBitAI/Qwen4-35B-A3B-4bit-paged) | on by default | 1,048,576 |
| [Qwen4-35B-A3B-8bit-paged](https://huggingface.co/GreenBitAI/Qwen4-35B-A3B-8bit-paged) | on by default | 1,048,576 |
| [DeepSeek-V4.1-Flash-1017-4bit-paged](https://huggingface.co/GreenBitAI/DeepSeek-V4.1-Flash-1017-4bit-paged) | `GBX_DEEPSEEK_MTP=on` | 1,048,576 |
| [GLM-5.3-Flash-4bit-paged](https://huggingface.co/GreenBitAI/GLM-5.3-Flash-4bit-paged) | `GBX_GLM53_MTP=on` | 1,048,576 |
| [Qwen3.8-Flash-Next-4bit-paged](https://huggingface.co/GreenBitAI/Qwen3.8-Flash-Next-4bit-paged) | `GBX_QWEN4_MTP=on` | 262,144 |
| [Qwen3.6-35B-A3B-4bit-paged](https://huggingface.co/GreenBitAI/Qwen3.6-35B-A3B-4bit-paged) | `GBX_QWEN35_MTP=on` | 262,144 |
| [Qwen3.6-35B-A3B-8bit-paged](https://huggingface.co/GreenBitAI/Qwen3.6-35B-A3B-8bit-paged) | `GBX_QWEN35_MTP=on` | 262,144 |
| [Qwen3.8-27B-4bit](https://huggingface.co/GreenBitAI/Qwen3.8-27B-4bit) | `GBX_QWEN35_MTP=on` | 262,144 |
| [Ternary-Bonsai-2-27B-gbx](https://huggingface.co/GreenBitAI/Ternary-Bonsai-2-27B-gbx) | `GBX_QWEN35_MTP=on` | 262,144 |
| [Inkling-2-Mini-paged](https://huggingface.co/GreenBitAI/Inkling-2-Mini-paged) | `GBX_INKLING2_MTP=on` | 1,048,576 |

They are collected at
[GreenBitAI for Apple Silicon and DGX Spark](https://huggingface.co/collections/GreenBitAI/greenbitai-for-apple-silicon-and-dgx-spark).

```bash
GBX_QWEN4_MTP=on gbx_lm --model GreenBitAI/Qwen3.8-Flash-Next-4bit-paged
```

Every token the draft head proposes is checked by the model itself, so the reply
is the model's own; the head only saves passes over the weights. Qwen4-35B-A3B
checks several proposed tokens in one pass, which rounds slightly differently
from checking them one by one, so a long reply can take another word at a near
tie -- a smaller difference than its 4-bit session cache makes.

**Paging.** The `-paged` builds keep their routed experts in `experts.bin`.
Where the weights fit in memory they are loaded from it and the model runs at
full speed; where they do not, experts stream from disk as tokens need them --
slower, but the model runs. Reading the machine decides that, not a flag;
`GBX_PAGING=off` holds the experts resident regardless. On a DGX Spark,
GLM-5.3-Flash and DeepSeek-V4.1-Flash page; the others run in memory.

**Qwen4-35B-A3B** (v0.8.9 or later) is Qwen's mixture-of-experts model (35B
parameters, 3B active, a 1M-token context): text, images and video, its own
draft head on by default, thinking off unless a request asks for it
(`reasoning_effort`: `low`, `high`, `xhigh`). The 4-bit build is 31.5 GiB and keeps
its trunk at 8 bits; a Mac with 16 GB runs it with its experts paged. Its
session cache is kept at 4 bits, its indexer at 8 past 128k tokens: 1M tokens
in about 8 GiB.

```bash
gbx_lm --model GreenBitAI/Qwen4-35B-A3B-4bit-paged
```

**Inkling-2-Mini** is Thinking Machines' looped mixture-of-experts model
(26.4B parameters, 3.4B active): its experts as published, an 8-bit trunk added
by GreenBit AI. It reads text and images -- the 0.6 GiB vision tower loads with
the first image. A Mac of 64 GB or more holds it whole; smaller Macs page its
experts, down to an 8 GB Mac in about 4 GiB. It thinks on every turn:
`reasoning_effort` sets how much, not whether.

```bash
gbx_lm --model GreenBitAI/Inkling-2-Mini-paged
```

**DFlash 2 for Qwen3.8-27B** (v0.8.3 or later). The 27B repository also carries
Inco AI's DFlash 2 draft in `dflash/` (1.3 GB, read only when asked for). It
proposes seven tokens in one pass of a small model: faster than the model's own
head on code and maths, slower on prose and chat, so it is a choice and not the
default. Text only; a request with images is served without drafting.

```bash
GBX_QWEN35_MTP=on GBX_QWEN35_DRAFT=dflash gbx_lm --model GreenBitAI/Qwen3.8-27B-4bit
```

### Speech

[Drama-3-8bit-paged](https://huggingface.co/GreenBitAI/Drama-3-8bit-paged)
(v0.8.5 or later) turns text into speech through `/v1/audio/speech`. Its audio
codec is a separate package, [gbx-codecs](https://github.com/GreenBitAI/gbx-codecs),
installed once:

```bash
python3 -m venv ~/.gbx-codecs && ~/.gbx-codecs/bin/pip install gbx-codecs
# on Linux (DGX Spark): ~/.gbx-codecs/bin/pip install "mlx[cuda13]" gbx-codecs
gbx_lm --model GreenBitAI/Drama-3-8bit-paged --voices_dir ~/voices
```

A voice is a short recording `NAME.wav` beside its transcript `NAME.txt` in
`--voices_dir`; ask for it with `"voice": "NAME"`, or `"default"` for none. The
model card has the details.

```bash
curl http://127.0.0.1:11688/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"GreenBitAI/Drama-3-8bit-paged","input":"Hello from gbx.","voice":"default"}' \
  -o hello.wav
```

### mlx-community models

Text models from [mlx-community](https://huggingface.co/mlx-community) whose
architecture [mlx-lm](https://github.com/ml-explore/mlx-lm) implements load as
they are:

```bash
gbx_lm --model mlx-community/Qwen3-0.6B-4bit
```

Checked with `mlx-community/Qwen3-0.6B-4bit` and
`mlx-community/Llama-3.2-1B-Instruct-4bit`. Checkpoints converted for other MLX
tools -- mlx-vlm, speech, embeddings -- are not supported, and a model stops on
the end-of-sequence tokens its own configuration declares.

## APIs

One port for all of them:

| path | for |
| --- | --- |
| `/v1/chat/completions` | anything written against the OpenAI API |
| `/v1/responses` | **Codex** |
| `/v1/messages` | **Claude Code** |
| `/v1/audio/speech` | text to speech (`wav` or `pcm`), with a speech model |

### Thinking

For models that think before they answer, a Chat Completions request can switch
it and set its depth:

| field | example | notes |
| --- | --- | --- |
| `enable_thinking` | `true` / `false` | off when not given; GLM-5.3-Flash and Inkling-2-Mini think either way, and take only their depth (`false` is Inkling-2-Mini's lowest, `none`) |
| `thinking` | `{"type": "enabled"}` | the same switch, spelled as GLM spells it; `enable_thinking` wins if both are given |
| `reasoning_effort` | `"low"`, `"high"`, ... | a word the model's chat template rejects is refused with a 400 naming the ones it takes; a template with no depth setting ignores the field. DeepSeek-V4.1 also takes an integer from 1 to 100, Inkling-2-Mini a number from 0 to 0.99 |

The reasoning comes back in `reasoning_content`, apart from the answer.

`GBX_ENABLE_THINKING` and `GBX_REASONING_EFFORT` set the same two for every
request from the server side: a bare value (`GBX_REASONING_EFFORT=low`) is a
default the request can override, and a `force:` prefix
(`GBX_REASONING_EFFORT=force:low`) overrides the request.

### Codex

A provider in `~/.codex/config.toml`:

```toml
[model_providers.gbx]
name = "gbx-lm"
base_url = "http://127.0.0.1:11688/v1"
wire_api = "responses"
```

and a profile in `~/.codex/gbx.config.toml`:

```toml
model_provider = "gbx"
model = "GreenBitAI/Qwen3.8-Flash-Next-4bit-paged"
model_context_window = 262144
```

### Claude Code

`~/.claude/gbx.settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:11688",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "GreenBitAI/Qwen3.8-Flash-Next-4bit-paged",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "GreenBitAI/Qwen3.8-Flash-Next-4bit-paged"
  }
}
```

Both clients ask for a small model for their own background work, so every name
in the settings has to be one this server is serving.

## Where things are kept

| path | holds |
| --- | --- |
| `~/.local/bin/gbx_lm` | the binary |
| `~/.libra/cache/onefile/gbx_lm` | the binary's unpacked runtime, recreated on the next start |
| `~/.libra/cache/models` | downloaded models, unless `HF_HOME` says otherwise |
| `~/.libra/cache/prompts` | saved prompt caches |
| `~/.libra/cache/mlx-ptx` | compiled CUDA kernels (DGX Spark), kept so later starts skip compiling; safe to remove |

To uninstall, remove the binary and the unpack directory:

```bash
rm -f ~/.local/bin/gbx_lm
rm -rf ~/.libra/cache/onefile/gbx_lm
```

Models and prompt caches stay until you remove them as well.
