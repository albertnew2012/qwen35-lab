# Qwen3.5 video path — where the code actually is

Everything below was read off the installed tree in `.venv`, with
`transformers 5.25.1` and `Qwen3.5-4B`. Line numbers are real; they will drift
if you upgrade transformers.

## The surprise: the code lives in two packages

`transformers/models/qwen3_5/` contains **no processor files** — only
`configuration_`, `modeling_`, `modular_`, and `tokenization_`. All image and
video preprocessing is borrowed from `qwen3_vl` / `qwen2_vl`:

```
preprocessor_config.json  ->  "processor_class": "Qwen3VLProcessor"
                              "image_processor_type": "Qwen2VLImageProcessorFast"
video_preprocessor_config.json -> "video_processor_type": "Qwen3VLVideoProcessor"
```

So breakpoints split across:

| What | File |
|---|---|
| prompt assembly, timestamp injection | `models/qwen3_vl/processing_qwen3_vl.py` |
| frame sampling, resize, patchify | `models/qwen3_vl/video_processing_qwen3_vl.py` |
| vision tower, LLM, attention | `models/qwen3_5/modeling_qwen3_5.py` |

Base path: `.venv/lib/python3.12/site-packages/transformers/`

## The pipeline, with line numbers

### 1 · decode → frames
`transformers/video_utils.py::load_video` — backend `pyav` (default). Your
`li6.mp4` is **AV1**, decoded by `libdav1d`, which PyAV 19.0.2 bundles. Nothing
needs transcoding.

Seeking 16 frames out of 20,944 took **77 s**, which is why `step_video.py`
caches frames to `frames_cache/*.npz`. Re-runs are instant.

### 2 · frames → patches
`video_processing_qwen3_vl.py`

| Line | Method | What it does |
|---|---|---|
| 139 | `sample_frames` | uniform indices; defaults `fps=2`, `min_frames=4`, `max_frames=768` |
| 187 | `resize` | `smart_resize` to fit the pixel budget, keeping aspect ratio |
| 227 | `patchify` | pads frames up to a multiple of `temporal_patch_size`, then flattens to `(seq_len, patch_dim)` |
| 267 | `_preprocess` | orchestrates the above |
| 343 | `get_num_of_video_patches` | token-count math without running anything |

**Watch out for `cap_pixels_per_frame`.** transformers warns that it does *not*
apply the per-frame pixel cap that the reference `qwen-vl-utils` applies, so
token counts can come out far higher than the official implementation. It
becomes the default in v5.22. `step_video.py` passes `True` explicitly.

### 3 · patches → placeholder tokens
`processing_qwen3_vl.py`

| Line | Method | What it does |
|---|---|---|
| 78 | `replace_video_token` | **the interesting one** — see below |
| 210 | `_calculate_timestamps` | frame indices + fps → seconds |
| 108 | `_get_num_multimodal_tokens` | token budgeting |

`replace_video_token` emits, **per temporal patch**:

```
<N.N seconds><|vision_start|><|video_pad|> * frame_seqlen<|vision_end|>
```

That is how Qwen3.5 knows *when* things happen — the clock is literally text in
the token stream, not something encoded in pixels. Measured on 16 frames of
`li6.mp4`:

```
<10.9 seconds><|vision_start|>[252 video tokens]<|vision_end|>
<54.5 seconds><|vision_start|>[252 video tokens]<|vision_end|>
... 5 more ...
<316.3 seconds><|vision_start|>[252 video tokens]<|vision_end|>
```

Note it raises `ValueError` if `video_metadata` is missing, and silently
defaults to `fps=24` if `metadata.fps is None` — which would make every
timestamp wrong. Always pass metadata.

### 4 · pixels → embeddings
`modeling_qwen3_5.py`

| Line | Symbol |
|---|---|
| 1035 | `Qwen3_5VisionPatchEmbed` |
| 1168 | `Qwen3_5VisionBlock` (×24 in the 4B) |
| 1055 | `Qwen3_5VisionPatchMerger` — the 2×2 merge |
| 1198 | `Qwen3_5VisionModel.forward` |
| 1538 | `Qwen3_5Model.get_video_features` |
| 1550 | `Qwen3_5Model.get_image_features` ← video just calls this |
| 1831 | `Qwen3_5ForConditionalGeneration.get_video_features` |

**Gotcha that cost me a debugging pass:** `get_video_features` returns a
`BaseModelOutputWithPooling`, and the LLM-ready embeddings are in
**`.pooler_output`** (a tuple, one entry per video), *not*
`.last_hidden_state`:

```
.last_hidden_state : (8064, 1024)   pre-merge,  one row per patch
.pooler_output[0]  : (2016, 2560)   post-merge, one row per LLM token
```

Line 1559 is where it splits `pooler_output` per video.

### 5 · embeddings → prompt
| Line | Symbol |
|---|---|
| 1563 | `get_placeholder_mask` — asserts features match token count |
| 1442 | `get_rope_index` — 3D mrope positions (time, height, width) |
| 1708 | `inputs_embeds.masked_scatter(video_mask, video_embeds)` |

Line 1599 is the assertion that produces the familiar *"Video features and
video tokens do not match"* error. If you ever see it, stage 2 and stage 4
disagree — compare the two numbers `step_video.py` prints.

`mrope_section = [11, 11, 10]` (line 147): the rotary dims are split across
temporal / height / width. Unlike Qwen3-VL, **there is no deepstack** in
Qwen3.5 — vision features enter once, at the embedding layer.

### 6 · the LLM
| Line | Symbol |
|---|---|
| 555 | `Qwen3_5GatedDeltaNet` — linear attention, **24 of 32 layers** |
| 824 | `Qwen3_5Attention` — full attention, **8 of 32 layers** |
| 937 | `Qwen3_5DecoderLayer` |
| 1284 | `Qwen3_5TextModel.forward` |
| 1657 | `Qwen3_5Model.forward` |

Measured layer map in the 4B (`D`=GatedDeltaNet, `A`=full attention):

```
DDDADDDADDDADDDADDDADDDADDDADDDA
```

Strict 3:1. The 27B is the same pattern at 64 layers (48 D / 16 A) — which is
why reading the 4B teaches you the 27B. Only the `A` layers hold a KV cache
that grows with sequence length; the `D` layers carry a fixed-size recurrent
state. That is the whole reason 262K context is affordable.

## Token math, verified

16 frames of 1920×1080, budget 4,194,304 px, `cap_pixels_per_frame=True`:

```
resized frame   384 x 672                      (smart_resize, 16:9 preserved)
video_grid_thw  t=8  h=24  w=42                t = 16 frames / temporal_patch_size 2
raw patches     8 * 24 * 42        =  8,064
video tokens    8,064 / merge_size^2 =  2,016   merge_size 2 -> 2x2
input_ids       2,116                           so 100 text tokens, 95% video
```

Rules of thumb:
- doubling `--num-frames` doubles tokens
- doubling `--max-pixels` doubles tokens
- one LLM token covers a **32×32 px region across 2 frames**
  (`patch_size 16` × `merge_size 2`, `temporal_patch_size 2`)

## Measured on this box (RTX 3090, 4B bf16)

```
model load          11.4 s
weights in VRAM      8.46 GiB
vision forward       0.61 s   (8,064 patches)
generation          18.1 tok/s
peak VRAM            8.89 GiB   of 23.5 total
```

Plenty of headroom — you can raise `--num-frames` or `--max-pixels`
considerably before running out.

## Suggested reading order

1. `--stop-after inputs` and read the printed prompt. Understand the timestamp
   interleaving before touching any tensors.
2. Breakpoint in `replace_video_token` (`processing_qwen3_vl.py:78`). Watch one
   `<N.N seconds>` block get built.
3. Breakpoint in `patchify` (`video_processing_qwen3_vl.py:227`). Watch
   `(T,H,W,C)` become `(seq_len, patch_dim)`.
4. Breakpoint in `Qwen3_5VisionPatchMerger.forward` (`modeling_qwen3_5.py:1065`).
   8,064 rows in, 2,016 out.
5. Breakpoint in `get_placeholder_mask` (`modeling_qwen3_5.py:1563`), then step
   to the `masked_scatter` at 1708. This is the moment vision becomes text.
6. Breakpoint in `Qwen3_5GatedDeltaNet.forward` (`modeling_qwen3_5.py:602`) and
   compare against `Qwen3_5Attention.forward` (852). Two different mechanisms
   in one stack.

In VS Code, every launch config sets `justMyCode: false` — without it the
debugger refuses to step into `site-packages` and you will never reach any of
the above.
