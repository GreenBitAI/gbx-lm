<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gbx-banner-dark.png">
  <img alt="gbx: fast local inference for low-bit LLMs" src="assets/gbx-banner-light.png" width="100%">
</picture>

> **Note:** the source code in this repository is an older version and is no
> longer where gbx-lm is developed. gbx-lm now ships as a signed binary, and
> the binary is the reference: use the [latest release](https://github.com/GreenBitAI/gbx-lm/releases/latest)
> rather than installing from this source.

gbx-lm is a local inference server for Apple Silicon Macs and, from v0.8.1,
the NVIDIA DGX Spark. It runs GreenBitAI's models -- including builds that run in
less memory than the model needs and ship their own draft heads for speculative
decoding -- as well as MLX models
from [mlx-community](https://huggingface.co/mlx-community), and serves them
behind the APIs that existing tools already speak: OpenAI's Chat Completions
and Responses, and Anthropic's Messages -- and, from v0.8.5, OpenAI's
speech route for text to speech.

## What's new in v0.8.15

- **Qwen3.6-35B-A3B writes 279 tokens/s** on an M3 Ultra, averaged over chat, prose, code, JSON
  and tool calls in three languages, and 237 behind a document of 16,000 tokens.
- **Qwen4-35B-A3B writes 219 tokens/s**: on an M3 Ultra, and on a DGX Spark, it drafts with
  DFlash 2 without being asked.
- **Ask on about a picture, and the answer begins at once**: Qwen3.5-4B's first word after
  0.06 s on an M2 Ultra, with a Retina screenshot in the conversation.
- **The DGX Spark starts, reads and writes faster**, whichever model it serves: Qwen3.6-35B-A3B
  reads a prompt of 8,000 tokens at 8,820 tokens/s and writes 172, Qwen3.8-Flash-Next 3,606 and 64.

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

The first line clears what an earlier version has unpacked. On a DGX Spark, write `gbx_lm-linux-arm64.tar.gz` in place of
`gbx_lm-darwin-arm64.tar.gz`, all three times.

```bash
rm -rf ~/.libra/cache/onefile/gbx_lm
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
The weights, 34 GB for this model, download on first use into `~/.libra/cache/models`. Set `HF_HOME` to
put them elsewhere, and `HF_TOKEN` if you meet the Hub's rate limits for
anonymous downloads. Where a model's repository has got a draft since you downloaded the model
(64 MB for Qwen3.5-4B, 405 MB for Qwen4-35B-A3B), the server fetches it in the background and
uses it from the next start on; `GBX_LATE_DRAFTS=off` leaves it where it is.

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
| `--prefill_step_size` | tokens per prefill step; lower uses less memory; sized from RAM if not given |
| `--log-level` | `TRACE` to `CRITICAL` (default `INFO`) |

### Large models on a Mac

A model of a few hundred GB, such as DeepSeek-V4.1 on a 512 GB Mac, needs macOS
to keep its memory wired, or decode can drop below 1 tok/s with the GPU idle.
The server sets MLX's wired limit itself, to macOS's recommended working set
(464 GiB on a 512 GB Mac), and keeps the memory wired for three minutes after a
request (`GBX_KEEP_WIRED=off` turns that off). To keep more than that, raise the
system's limits before starting the server (values for 512 GB; they last until a
reboot):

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
`chat`, and `generate` lets a model reason before it answers, which counts against it.
`gbx_lm generate -h` and `gbx_lm chat -h` list the other options, and each model's
draft-head switch below works here as it does for the server. Anything else on
the command line starts the server; an older binary takes `generate` for a
server option and stops, so upgrade first.

## Models

### Supported models

Each has a model card with its measurements and the details that are particular
to it. Muse Glimmer is Meta's own release; the others are GreenBit AI's builds. All of them
come with a draft: a head in `mtp/`, or `mtp.safetensors` for Inkling-2-Mini and NemoChonk,
and a small model of Meta's for Muse Glimmer. It proposes the next tokens and the model checks them. The
table says where it is on by itself and which switch turns it on elsewhere; the same switch
with `off` turns it off. On a Mac that cannot hold the whole of Flash-Next it pays from 64 GB
up; on 48 GB `GBX_QWEN4_MTP=on` still pays for long answers (87 tokens/s instead of 69).

| model | draft head switch | context |
| --- | --- | --- |
| [Qwen4-35B-A3B-4bit-paged](https://huggingface.co/GreenBitAI/Qwen4-35B-A3B-4bit-paged) | on by default, `GBX_QWEN4_MTP=off` turns it off | 1,048,576 |
| [Qwen4-35B-A3B-8bit-paged](https://huggingface.co/GreenBitAI/Qwen4-35B-A3B-8bit-paged) | on by default, `GBX_QWEN4_MTP=off` turns it off | 1,048,576 |
| [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | on by default where there is room for it, `GBX_MUSE_DRAFT=off` turns it off | 1,048,576 |
| [NemoChonk-Nano-95B-A7B-Preview-4bit-paged](https://huggingface.co/GreenBitAI/NemoChonk-Nano-95B-A7B-Preview-4bit-paged) | on by default from 64 GB of memory up, else `GBX_ML5_MTP=on` | 1,048,576 |
| [DeepSeek-V4.1-Flash-1214-4bit-paged](https://huggingface.co/GreenBitAI/DeepSeek-V4.1-Flash-1214-4bit-paged) | `GBX_DEEPSEEK_MTP=on` | 1,048,576 |
| [GLM-5.3-Flash-4bit-paged](https://huggingface.co/GreenBitAI/GLM-5.3-Flash-4bit-paged) | `GBX_GLM53_MTP=on` | 1,048,576 |
| [Qwen3.8-Flash-Next-4bit-paged](https://huggingface.co/GreenBitAI/Qwen3.8-Flash-Next-4bit-paged) | on by default on a DGX Spark and on a Mac from 64 GB of memory up, else `GBX_QWEN4_MTP=on` | 262,144 |
| [Qwen3.6-35B-A3B-4bit-paged](https://huggingface.co/GreenBitAI/Qwen3.6-35B-A3B-4bit-paged) | on by default where the whole model is held in memory, else `GBX_QWEN35_MTP=on` | 262,144 |
| [Qwen3.6-35B-A3B-8bit-paged](https://huggingface.co/GreenBitAI/Qwen3.6-35B-A3B-8bit-paged) | on by default where the whole model is held in memory, else `GBX_QWEN35_MTP=on` | 262,144 |
| [Qwen3.8-27B-4bit](https://huggingface.co/GreenBitAI/Qwen3.8-27B-4bit) | on by default where there is room for it, else `GBX_QWEN35_MTP=on` | 262,144 |
| [Ternary-Bonsai-2.5-27B-gbx](https://huggingface.co/GreenBitAI/Ternary-Bonsai-2.5-27B-gbx) | on by default where there is room for it, else `GBX_QWEN35_MTP=on` | 262,144 |
| [Ternary-Bonsai-2-27B-gbx](https://huggingface.co/GreenBitAI/Ternary-Bonsai-2-27B-gbx) | on by default where there is room for it, else `GBX_QWEN35_MTP=on` | 262,144 |
| [Inkling-2-Mini-paged](https://huggingface.co/GreenBitAI/Inkling-2-Mini-paged) | on by default on an Ultra Mac that holds it whole and on a DGX Spark, else `GBX_INKLING2_MTP=on` | 1,048,576 |

GreenBit AI's are collected at
[GreenBitAI for Apple Silicon and DGX Spark](https://huggingface.co/collections/GreenBitAI/greenbitai-for-apple-silicon-and-dgx-spark).

```bash
gbx_lm --model GreenBitAI/Qwen3.6-35B-A3B-4bit-paged
```

Every token the draft head proposes is checked by the model itself, so the reply
is the model's own; the head only saves passes over the weights. Qwen4-35B-A3B
checks several proposed tokens in one pass, which rounds slightly differently
from checking them one by one, so a long reply can take another word at a near
tie -- a smaller difference than its 4-bit session cache makes.

**Paging.** The `-paged` builds also run on machines with less memory than the model
needs. Where the weights fit in memory the model runs at full speed; where they do not,
it runs in the memory there is -- slower, but it runs (each card names the least memory
its model needs). Reading the machine decides which of the two, not a flag. On a Mac a
model takes what the other programs leave, and gives some of it back between two
questions when they need more; `GBX_PAGING_FILL=off` leaves a quarter of the memory alone
from the start. `GBX_PAGING=off` holds the whole model in memory regardless, and
`GBX_PAGING_BUDGET=36` plans a model into 36 GB; the rest of the program and a long
conversation come on top, 4 to 6 GB with Flash-Next. Of several in one server
(`--model_list`) one can be named: `GBX_PAGING_BUDGET=Qwen3.8-Flash-Next-4bit-paged=36`.
On a DGX Spark, GLM-5.3-Flash and DeepSeek-V4.1-Flash page; the others run in memory.

What that comes to on a smaller Mac, in tokens per second:

| a Mac of | Qwen4-35B-A3B | Qwen3.6-35B-A3B | Qwen3.8-Flash-Next | NemoChonk-Nano-95B |
| --- | --- | --- | --- | --- |
| 8 GB | 14 | 18 | | |
| 16 GB | 43 | 44 | | |
| 24 GB | 77 | 80 | | |
| 32 GB | 114 | 125 | 47 | 22 |
| 36 GB | 127 | 135 | 57 | 35 |
| 48 GB | 154 (whole) | 223 (whole) | 69 | 62 |
| **64 GB** | | | **97** | **118** |

Measured on a Mac Studio with the memory, the plan and the defaults of such a Mac: the
median of nine short questions, thinking off or low. The Studio has an M3 Ultra with
819 GB/s of memory bandwidth. A Mac of that size has less, a Max chip half to three quarters
of it and a Pro a fifth to a third, and is slower for it. A prompt of 8,000 tokens is read at
2,100 tokens per second by Qwen4-35B-A3B and at 2,550 by Qwen3.6-35B-A3B on 16 GB, at 640 and
990 on 8 GB; at 1,080 by Flash-Next and 1,710 by NemoChonk on 64 GB, at 870 and 1,370 on 36.

On these Macs Flash-Next's answers differ slightly from those of the model held whole: of 106
long calculations it gets 104 to 106 right on each of them, and 106 held whole. `GBX_PAGING_SOFT=off` gives exactly
the same model, at 30 to 40% of the speed. NemoChonk's answers are the same everywhere.

**Qwen4-35B-A3B** (v0.8.9 or later) is Qwen's mixture-of-experts model (35B
parameters, 3B active, a 1M-token context): text, images and video, its own
draft head on by default, thinking off unless a request asks for it
(`reasoning_effort`: `low`, `high`, `xhigh`). The 4-bit build is 34 GB (31.9 GiB) and keeps
its trunk at 8 bits; a Mac with 8 GB runs it in the memory it has. A
conversation with a `prompt_cache_key` and a system message is kept at 4 bits: 1M tokens
in about 8 GiB, in 16 bits three times that.

```bash
gbx_lm --model GreenBitAI/Qwen4-35B-A3B-4bit-paged
```

**NemoChonk-Nano-95B-A7B** (v0.8.13 or later) is Mistral's mixture-of-experts model
(95B parameters, 7B active, a 1M-token context): text, images and tool calls, its own
draft head on by default from 64 GB of memory up. Its experts are Mistral's own 4-bit weights, not quantized
again, and its trunk is at 8 bits. A machine with 96 GB or more, a DGX Spark among them,
holds it whole; a smaller Mac runs it in the memory it has, and 64 GB is what this
build was made for. It thinks before every answer: `reasoning_effort` (`low`, `high`,
`max`) sets how much, not whether. The weights stay under Mistral's licence, which asks
whoever offers the model as a service to have one of their own.

```bash
gbx_lm --model GreenBitAI/NemoChonk-Nano-95B-A7B-Preview-4bit-paged
```

**Muse Glimmer 1.5 30B** (v0.8.14 or later) is Meta's dense model (30B parameters, a
1M-token context): text, images, video and tool calls. gbx reads Meta's own 4-bit release
as it is, 16 GB, with nothing converted or quantized again, and downloads Meta's draft
model with it (1.8 GB; `GBX_MUSE_DRAFT=off` goes without). It runs on a Mac with 32 GB or
more, conversations of 160,000 tokens included; one with 24 GB holds it without the draft,
with little else open and some 40,000 tokens at most. On an M3 Ultra it writes 107 tokens
per second, the mean of twelve kinds of text, and reads a prompt at 500. It thinks before
every answer: `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) sets how much, not
whether. The weights are Apache-2.0 with a usage policy of Meta's, which does not offer
them in every country.

```bash
gbx_lm --model meta-models/Muse-Glimmer-1.5-30B-INT4
```

**Inkling-2-Mini** is Thinking Machines' looped mixture-of-experts model
(26.4B parameters, 3.4B active): its experts as published, an 8-bit trunk added
by GreenBit AI. It reads text and images -- the 0.6 GiB vision tower loads with
the first image. A Mac of 64 GB or more holds it whole; smaller Macs, from 16 GB
up, run it in the memory they have. It thinks on every turn: `reasoning_effort`
sets how much, not whether.

```bash
gbx_lm --model GreenBitAI/Inkling-2-Mini-paged
```

**DFlash 2 for Qwen3.8-27B.** The 27B repository also carries Inco AI's DFlash 2 draft in
`dflash/` (1.3 GB). It is faster than the model's own head on code, maths, tool calls and long
contexts, and slower on Chinese prose. On a DGX Spark it drafts by default
(`GBX_QWEN35_DRAFT=mtp` takes the head); on a Mac it is a choice, and read only when asked for:

```bash
GBX_QWEN35_DRAFT=dflash gbx_lm --model GreenBitAI/Qwen3.8-27B-4bit
```

**DFlash 2 for Qwen4-35B-A3B.** Both repositories carry Inco AI's draft for that model in
`dflash/` as well (405 MB). On code, tool calls, sums and answers about pictures it is clearly
faster than the model's own head, on Chinese and German prose somewhat slower. On a Mac with an
M3 Ultra and on a DGX Spark it drafts by default (`GBX_QWEN4_DRAFT=mtp` takes the head);
elsewhere it is a choice, and read only when asked for:

```bash
GBX_QWEN4_DRAFT=dflash gbx_lm --model GreenBitAI/Qwen4-35B-A3B-4bit-paged
```

### Speech

[Drama-3-8bit-paged](https://huggingface.co/GreenBitAI/Drama-3-8bit-paged)
(v0.8.5 or later) turns text into speech through `/v1/audio/speech`. Its audio
codec is a separate package, [gbx-codecs](https://github.com/GreenBitAI/gbx-codecs),
installed once. It needs Python 3.10 or later; the `python3` of Apple's developer tools is
3.9. On a DGX Spark, write `"mlx[cuda13]" gbx-codecs` in place of `gbx-codecs`:

```bash
python3 -m venv ~/.gbx-codecs && ~/.gbx-codecs/bin/pip install gbx-codecs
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

### Images and video

Models that see images take them as OpenAI `image_url` parts with the picture
inline, as a base64 `data:` URL; a web address is refused. The Qwen and Bonsai models take
video as well, the way vLLM takes it: a `video_url` part, or Qwen's own `video` part (a
URL, or a list of frames with their `fps`). A video's `data:` URL works out of the box;
video files on the server and web addresses of videos are allowed with
`GBX_ALLOWED_LOCAL_MEDIA_PATH` (one directory) and
`GBX_ALLOWED_MEDIA_DOMAINS` (comma-separated hosts). GIF, WebP and APNG are read
directly; mp4 and other files go through `ffmpeg` when it is on the PATH (gbx-lm
calls it, it does not ship it), and on a Mac without it, mp4 and mov through
macOS's own frameworks. A clip is sampled at 2 frames a second, at most 32
frames, and decoded once a session. From the command line, `gbx_lm generate`
takes `--images` and `--video` (with `--video-fps`).

### JSON, and calls that are demanded

`response_format` with `json_object` or a `json_schema`, and a `tool_choice` that is
`required` or names a tool, hold the reply to that while the model writes it: JSON
parses and fits its schema, and the call is there, unless `max_tokens` cuts it off.
The model is told the schema as well, with the descriptions of its fields. Beside tools that
it may call it calls or answers as it likes: its answer comes as JSON, and what it said in words
first as reasoning.
`/v1/responses` takes the first as `text.format`, `/v1/messages` as
`output_config.format`, and `any` or `tool` for the second. What cannot be held to is a
400 that says why.

### Thinking

For models that think before they answer, a Chat Completions request can switch
it and set its depth:

| field | example | notes |
| --- | --- | --- |
| `enable_thinking` | `true` / `false` | off when not given; GLM-5.3-Flash thinks either way, and takes only its depth; Inkling-2-Mini, NemoChonk and Muse Glimmer think either way too, `false` gives them their lowest depth, `none`, `low` and `low` |
| `thinking` | `{"type": "enabled"}` | the same switch, spelled as GLM spells it; `enable_thinking` wins if both are given |
| `reasoning_effort` | `"low"`, `"high"`, ... | a word the model's chat template rejects is refused with a 400 naming the ones it takes, except `"off"` (or `"none"`), which is `enable_thinking: false` on a model without that word; a template with no depth setting ignores the field. DeepSeek-V4.1 also takes an integer from 1 to 100, Inkling-2-Mini a number from 0 to 0.99 in quotes (`"0.5"`). Alone it switches thinking on for Qwen4-35B-A3B only: other models that have a switch need `enable_thinking: true` beside it |

The reasoning comes back in `reasoning_content`, apart from the answer.

`GBX_ENABLE_THINKING` and `GBX_REASONING_EFFORT` set the same two for every
request from the server side: a bare value (`GBX_REASONING_EFFORT=low`) is a
default the request can override, and a `force:` prefix
(`GBX_REASONING_EFFORT=force:low`) overrides the request.

### Conversations

A conversation is read once. The server recognises the one a request goes on with by
its prompt and reads only what is new. That needs no field, on any of the three APIs.

- Send each reply back as it came. One that was changed is read again, with what
  follows it. Reasoning does not have to come back.
- `prompt_cache_key` gives a conversation a session of its own, which only requests with
  that key use. If several customers share a server, give each a key: without one, a
  fast first token can tell a client that somebody sent the same beginning before.
- `usage.prompt_tokens_details.cached_tokens` is the number of prompt tokens that were
  not read again, exactly.
- 16 sessions stay, then the one used longest ago goes. `--no-auto-session` serves
  requests without a key without a cache.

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

Start them with `codex -p gbx` and `claude --settings ~/.claude/gbx.settings.json`. Both
ask for a small model for their own background work, so every name in the settings has to
be one this server is serving.

## Where things are kept

| path | holds |
| --- | --- |
| `~/.local/bin/gbx_lm` | the binary |
| `~/.libra/cache/onefile/gbx_lm` | the binary's unpacked runtime, recreated on the next start |
| `~/.libra/cache/models` | downloaded models, unless `HF_HOME` says otherwise |
| `~/.libra/cache/prompts` | saved prompt caches |
| `~/.libra/cache/mlx-ptx` | compiled CUDA kernels (DGX Spark), kept so later starts skip compiling; safe to remove |
| `~/.libra/logs/gbx_lm.log` | the log, a new file every day, kept for 30 days |

To uninstall, remove the binary and the unpack directory:

```bash
rm -f ~/.local/bin/gbx_lm
rm -rf ~/.libra/cache/onefile/gbx_lm
```

Models, prompt caches and logs stay until you remove them as well.

## Licences

The binary carries [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm)
([MIT](licenses/LICENSE.mlx.txt)) and [llguidance](https://github.com/guidance-ai/llguidance) ([MIT](licenses/LICENSE.llguidance.txt)).
