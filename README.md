# qwen35-lab — ask Qwen3.5-VL about images and video

A local `transformers` VLM you can point at a file. One script: [`vlm.py`](vlm.py).

A counterpart to `../vlm/`, which drives Ollama. Ollama is llama.cpp (C++, fused
kernels); this runs the HF `transformers` implementation in Python, so the whole
pipeline is ordinary readable code. `../vlm/` is untouched — different stack,
different folder.

## Why Qwen3.5 and not 3.8

Qwen3.6 ships only 27B and 35B-A3B; Qwen3.8 only 27B and 2.4T. Qwen3.5 is the
most recent generation with small models, so it is the only one you can hold in
24 GB at bf16 and still have room for video frames.

The architecture is **identical across sizes** — `Qwen3_5ForConditionalGeneration`,
same 3:1 linear/full attention ratio, same vision tower design. The 27B is this
model with 64 layers instead of 32. Ollama even reports your `qwen3.8:latest`
as `architecture: qwen35`, so this *is* the code path you are already running.

## Setup

```bash
uv venv --python 3.12.14 .venv
uv pip install --python .venv -r requirements.txt --torch-backend cu128
```

The model weights are not in git; put `Qwen3.5-4B/` next to `vlm.py` (or pass `--model`).

| | |
|---|---|
| Python | 3.12.14 via `uv` (system python is 3.8.10 — too old) |
| torch | 2.11.0+cu128 |
| transformers | 5.25.1 |
| video decode | PyAV 19.0.2 → `libdav1d` (li6.mp4 is AV1) |
| model | `Qwen3.5-4B`, bf16, 9.34 GB, sha256-verified |

## Run it

```bash
cd ~/Desktop/qwen35-lab

./vlm.py photo.jpg                                   # describe one image
./vlm.py clip.mp4 -p "What happens, and when?"       # video, with timestamps
./vlm.py a.jpg b.jpg c.jpg -p "What changed?"        # several images at once
./vlm.py clip.mp4 --frames 32 -n 1024 --think        # more frames, longer answer
./vlm.py photo.jpg -q > answer.txt                   # answer only, to a file
```

The answer **streams** as it is generated. Progress goes to stderr and the answer
to stdout, so `-q` plus a redirect gives you clean text.

Or press **F5** in VS Code: *Describe the open file* runs on whatever you have
focused in the editor; *Ask about a file…* prompts for a path and a question.

Images and videos take different code paths inside the model, so the type comes
from the extension. Pass one video, or any number of images — not both.

## Flags

| Flag | Default | Effect |
|---|---|---|
| `-p`, `--prompt` | "Describe what you see in detail." | the question |
| `-n`, `--max-new-tokens` | 512 (4096 with `--think`) | generated-token cap; reasoning counts against it |
| `--frames` | 16 | frames sampled across a video; doubles tokens |
| `--max-pixels` | 4,194,304 | total pixel budget — the main lever on speed and VRAM |
| `--think` | off | reason in a `<think>` block first, printed to stderr; slower, usually better |
| `-q`, `--quiet` | off | suppress progress, print only the answer |
| `--cpu` | off | no GPU (slow) |
| `--no-cache` | off | re-decode instead of reusing `frames_cache/` |
| `--model` | `./Qwen3.5-4B` | a different checkpoint |

Decoded frames are cached in `frames_cache/`, keyed by file **mtime** and frame
count. Worth it: seeking 16 frames out of li6.mp4's 20,944 AV1 frames takes ~84 s,
and the cached re-run finishes in ~13 s total.

## One frame is not a one-frame video — it is an image

The video path asserts `t > temporal_factor(2)`, so a single frame raises
`ValueError: t:1 must be larger than temporal_factor:2`. `vlm.py` detects this
and routes a 1-frame video through the image path instead. The contrast between
the two paths (measured at `--max-pixels 1048576`):

| | 1 frame (image) | 8 frames (video) |
|---|---|---|
| processor | `Qwen2VLImageProcessor` | `Qwen3VLVideoProcessor` |
| grid | `t=1 h=48 w=84` | `t=4 h=16 w=30` |
| tokens | 1,008 image | 480 video |
| timestamps | none | `<21.8s> <109.1s> <196.3s> <283.6s>` |
| placeholder | `<\|image_pad\|>` | `<\|video_pad\|>` |
| scatter line | `modeling_qwen3_5.py:1699` | `:1708` |
| features via | `get_image_features` | `get_video_features` → *calls the image one* |

That last row is the real insight: video is images plus a temporal axis plus
timestamps injected as text. Nothing else differs — which is also why the model
can answer *when* something happened. The clock is in the token stream, not the
pixels.

## The Hub-kernels trap

`vlm.py` sets `USE_HUB_KERNELS=NO` and `HF_HUB_DISABLE_PROGRESS_BARS=1` before
importing transformers.

Left at its default, the `kernels` package re-validates four
`kernels-community` repos (`fla`, `mamba-ssm`, `einops`, `activation`) against
the Hub on **every run** — about 12 request rounds transferring **zero bytes**,
because all 13 MB is already in `~/.cache/huggingface/`. The `hf_xet` progress
bars that announce this say "Fetching 335 files" and "Download complete", which
reads exactly like a re-download of the model. It is not; the model is local and
never leaves the disk.

Measured on a 256-token answer about one image:

| | startup | generation | total |
|---|---|---|---|
| `USE_HUB_KERNELS=NO` | fast | 17.2 s | **27.2 s** |
| `USE_HUB_KERNELS=YES` | +8.5 s | 14.9 s | 33.4 s |

The compiled kernels generate ~13% faster but cannot earn back the startup cost
until roughly 1000 tokens, so `NO` is the default. Export `USE_HUB_KERNELS=YES`
for long answers. With kernels off, transformers logs four "falling back to its
reference PyTorch implementation" warnings *during* generation, which splice into
the streamed answer — `vlm.py` silences them via `set_verbosity_error()`.

## Where the code actually is

See **[WALKTHROUGH.md](WALKTHROUGH.md)** — it maps each stage to a file and line
in the installed tree, with the two gotchas that cost a debugging pass
(`pooler_output` vs `last_hidden_state`, and the fact that preprocessing lives in
`qwen3_vl`/`qwen2_vl` while modeling lives in `qwen3_5`).

Caveat: some line numbers in it have drifted against the installed
`transformers 5.25.1`. Resolve them at runtime instead of trusting a constant:

```python
import inspect
from transformers.models.qwen3_5 import modeling_qwen3_5 as m

fn = inspect.unwrap(m.Qwen3_5GatedDeltaNet.forward)
code = fn.__code__
body = [ln for *_, ln in code.co_lines() if ln and ln > code.co_firstlineno]
print(f"{inspect.getsourcefile(fn)}:{min(body)}")
```

Use the first body line, **not** `co_firstlineno`. Most forwards here are
decorated (`@deprecate_kwarg`, `@force_accelerate_hooks`, `@auto_docstring`), and
`co_firstlineno` points at the outermost decorator — a breakpoint there fires
once at class-definition time and never on a call.

Entry points worth knowing:

| what | where |
|---|---|
| `generate` | `transformers/generation/utils.py:2696` |
| the decode loop (once per token) | `transformers/generation/utils.py:3169` |
| one full forward | `modeling_qwen3_5.py:1914` |
| vision → text merge | `modeling_qwen3_5.py:1673` |
| the LLM | `modeling_qwen3_5.py:1313` |
| linear attention (24 of 32 layers) | `modeling_qwen3_5.py:609` |
| full attention (8 of 32 layers) | `modeling_qwen3_5.py:860` |

## Known limits

- **16 frames over 349 s is one frame every 21.8 s.** Fast cuts and brief
  on-screen text are simply not sampled. That is a sampling choice, not a model
  failure — same caveat as `../vlm/README.md`. Raise `--frames` if it matters.
- **No audio.** Qwen3.5 is vision-only here, so anything stated only in
  narration (the car's name, the price) cannot be recovered. This is the open
  thread in `../vlm/RESUME.md`, and it is still open.
- The 4B is a small model. Use it to understand the *mechanism*; use
  `qwen3.8:latest` in Ollama when you want the best answer.
