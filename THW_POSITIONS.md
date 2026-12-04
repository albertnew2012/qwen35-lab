# THW positions in Qwen3.5: index, position, and the "subtract a number"

All numbers below come from a real run: **3 images** (`data/frames/f_009, f_025, f_053`)
plus the question *"These are three frames in order. What changed between them?"*
(launch config 2). Line numbers are for transformers 5.25.1 in `.venv`.

- `Q` = [`modeling_qwen3_5.py`](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py)
- `G` = [`generation/utils.py`](.venv/lib/python3.12/site-packages/transformers/generation/utils.py)

---

## 1. Two numbers per token

Every token has two different numbers:

| | **Index** | **Position** |
|---|---|---|
| What it is | Its place in the sequence | The number RoPE uses for "where am I" |
| Values | 0, 1, 2, … 1037 | three parts: **(T, H, W)** |
| Rule | +1 for every token, always | +1 per **text** token, but an image uses fewer numbers than it has tokens |
| Used for | the causal mask, cache slots | rotating Q and K in attention (RoPE) |

For **text**, T = H = W and position = index (until the first image).
For **images**, the two drift apart. That drift is the whole story.

---

## 2. The rules for T, H, W

A single **counter** starts at 0 and walks through the prompt
(`get_rope_index`, [Q:1442](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1442), loop at
[Q:1508-1525](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1508-L1525)).

**Text token:**
```
(T, H, W) = (c, c, c)          then  c += 1
```

**Image** with a token grid of `rows × cols` (after the 2×2 merge), starting at counter `c`:
```
T = c                           same for every token in the image
H = c + row                     row = 0 … rows-1
W = c + col                     col = 0 … cols-1
then  c += max(rows, cols)      ← NOT rows*cols
```
([Q:1390](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1390) `get_vision_position_ids`, advance at
[Q:1524](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1524))

**Video:** split into one grid per frame ([Q:1475-1478](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1475-L1478)),
and each frame is treated like an image with its own T = its start counter. Frames are
separated by `<N.N seconds>` text, and that text is what tells the model real time.
**T is not a clock**: it's just the counter value where the frame starts.

### Tiny example

`A B [image 2 rows × 3 cols] C D`, which is 10 tokens:

| Token | Index | (T, H, W) |
|---|---|---|
| A | 0 | (0, 0, 0) |
| B | 1 | (1, 1, 1) |
| image row 0 | 2, 3, 4 | (2,2,2) (2,2,3) (2,2,4) |
| image row 1 | 5, 6, 7 | (2,3,2) (2,3,3) (2,3,4) |
| C | 8 | (5, 5, 5) ← counter jumped 2 → 2+max(2,3) = 5 |
| D | 9 | (6, 6, 6) |

10 tokens, but positions only go up to 6.

---

## 3. The real run, segment by segment

Each frame: `image_grid_thw = [1, 28, 48]` patches → ÷2 merge → **14 rows × 24 cols = 336 tokens**.

| Segment | Index | Tokens | (T, H, W) | Counter after |
|---|---|---|---|---|
| text (`<\|im_start\|>user\n` + vision-start) | 0–3 | 4 | 0 … 3 | 4 |
| **image 1** | 4–339 | 336 | T=4, H 4…17, W 4…27 | 4+24 = **28** |
| text (vision-end, vision-start) | 340–341 | 2 | 28 … 29 | 30 |
| **image 2** | 342–677 | 336 | T=30, H 30…43, W 30…53 | 30+24 = **54** |
| text | 678–679 | 2 | 54 … 55 | 56 |
| **image 3** | 680–1015 | 336 | T=56, H 56…69, W 56…79 | 56+24 = **80** |
| text (vision-end, question, assistant header) | 1016–1037 | 22 | 80 … **101** | 102 |

```
indices:    1038  (0 … 1037)
positions:  30 text + 3 × 24 image = 102  (0 … 101)
```

### What the tensor looks like inside an image

Printing `vision_positions` shows identical rows only because PyTorch hides the middle,
and the first and last columns are text. Inside image 1, `vision_positions[:, 0, 24:34]`:

```
index:  24  25  26  27 | 28  29  30  31  32  33
T:       4   4   4   4 |  4   4   4   4   4   4    same image → same T
H:       4   4   4   4 |  5   5   5   5   5   5    next row → H+1
W:      24  25  26  27 |  4   5   6   7   8   9    wraps back to the left edge
        └ row 0, cols 20–23 ┘ └ row 1, cols 0–5 ┘
```
(W − 4 = column, H − 4 = row, because image 1 starts at counter 4.)

Index 27 and 28 are neighbours in the sequence but far apart in the picture, and the
positions say so: W differs by 23. Index 4 and 28 are 24 apart in the sequence but
vertically adjacent, so H differs by 1. **Position distance follows picture distance.**

---

## 4. Why THW at all

RoPE makes the attention score depend on the **difference** between two tokens'
positions. One plain 1-D counter would make "the patch directly below" 24 steps away
and "the last patch of a row vs. the first of the next" 1 step away. That scrambles the
picture. Separate H and W keep vertical and horizontal neighbours close.

How the three parts are used ([Q:131-196](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L131-L196)):
- head_dim = 256, `partial_rotary_factor = 0.25` → 64 rotated dims = **32 rotation pairs**
- `mrope_section = [11, 11, 10]` → 11 pairs follow T, 11 follow H, 10 follow W,
  **interleaved** `T H W T H W …` so each axis gets both fast and slow frequencies
- For text, T = H = W, so every pair turns by the same angle. That's exactly ordinary
  1-D RoPE, so text loses nothing.
- Only the **8 full-attention layers** apply it ([Q:873](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L873)).
  The 24 Gated DeltaNet layers use no RoPE.

Why advance by `max(rows, cols)` instead of 336: the image's own positions only span 24
numbers, so the text after it only needs to start past that. Skipping 336 would make the
text after an image look far from the text before it, and large images or long videos
would push positions past the range the model trained on.

---

## 5. The "subtract a number": `rope_deltas`

Once images exist, **index ≠ position**. The gap is saved once as:

```
rope_deltas = (max position + 1) − number of tokens
            = (101 + 1) − 1038
            = −936
```
(computed in `get_rope_index`, returned at [Q:1530-1532](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1530-L1532),
stored as `self.model.rope_deltas` at [Q:1978](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1978))

It's negative because images use **fewer** positions (24) than tokens (336).

Its use: convert an index to a position **without re-running the layout**.
After the prompt, every new token is text, so index and position both go up by exactly 1
per token, and the gap never changes:

| New token | Index | + (−936) | (T, H, W) |
|---|---|---|---|
| 1st | 1038 | | (102, 102, 102) |
| 2nd | 1039 | | (103, 103, 103) |
| 3rd | 1040 | | (104, 104, 104) |

Text-only prompt → index = position → `rope_deltas = 0` ([Q:1979-1983](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1979-L1983)).

---

## 6. How positions flow through `generate`

### Step A: built once, before prefill

[G:2892-2893](.venv/lib/python3.12/site-packages/transformers/generation/utils.py#L2892-L2893) calls
`_prepare_position_ids_for_generation` ([Q:1950](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1950)):

1. `text_positions` = plain index 0 … 1037
2. images present → `get_rope_index` → T/H/W rows + `rope_deltas = −936`
3. stack them ([Q:1986-1987](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1986-L1987)):

`position_ids`, shape `[4, 1, 1038]`:
```
row 0  index : 0 1 2 3 4 5 6 … 1037
row 1  T     : 0 1 2 3 4 4 4 …  101
row 2  H     : 0 1 2 3 4 4 4 …  101
row 3  W     : 0 1 2 3 4 5 6 …  101
```
Stored in `model_kwargs["position_ids"]`.

### Step B: prefill (one forward, all 1038 tokens)

`_sample` → `_prefill` ([G:3211](.venv/lib/python3.12/site-packages/transformers/generation/utils.py#L3211)) →
`self(**model_inputs)` ([G:4346](.venv/lib/python3.12/site-packages/transformers/generation/utils.py#L4346)) → `forward` ([Q:1859](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1859)).

Inside the text model ([Q:1328-1330](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1328-L1330)) the 4 rows are split:
```python
text_position_ids = position_ids[0]    # index   → builds the causal mask
position_ids      = position_ids[1:]   # T, H, W → RoPE
```
then [Q:1352](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1352) turns T/H/W into cos/sin for the 8 attention layers.

### Step C: decode (one forward per new token)

After each step, `_update_model_kwargs_for_generation`
([G:1276-1286](.venv/lib/python3.12/site-packages/transformers/generation/utils.py#L1276-L1286)) appends **last column + 1**:

```
last prompt column  [1037, 101, 101, 101]
after token 1       [1038, 102, 102, 102]
after token 2       [1039, 103, 103, 103]
```

`prepare_inputs_for_generation` ([G:719-723](.venv/lib/python3.12/site-packages/transformers/generation/utils.py#L719-L723))
slices `position_ids[..., -1:]`, so each decode forward receives **only the new
token's column**, e.g. `[1038, 102, 102, 102]`.

> **Important:** in a plain `model.generate(...)` call, decode positions come from
> this **"last + 1"** rule, not from adding `rope_deltas`. Both give the same
> numbers. `rope_deltas` is computed and stored, but this path doesn't need it.

### So where is `rope_deltas` actually used?

| Situation | Code | What happens |
|---|---|---|
| `generate` called again on a cache that already holds tokens (continuing a chat), no new images | [Q:1961-1964](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1961-L1964) | `position = index + rope_deltas` |
| `forward` called **without** `position_ids` with a non-empty cache (e.g. your own hand-written decode loop) | `compute_3d_position_ids` [Q:1638-1648](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1638-L1648) | `position = arange(cache_len, …) + rope_deltas` |
| New images arrive mid-conversation | [Q:1961](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1961) `has_new_vision_tokens` | shortcut skipped, layout recomputed |

---

## 7. Don't confuse with the vision encoder's positions

Image patches get positions **twice**:

| | Vision encoder (before merge) | Language model (this file's topic) |
|---|---|---|
| Unit | 16×16 patch, 4032 of them | merged token, 1008 of them |
| Axes | 2: (row, col) | 3: (T, H, W) |
| Origin | every image from (0, 0) | offset by where the image sits in the prompt |
| Plus | a learned 48×48 table, resized | (none) |
| Attention | within one image only (`cu_seqlens`), both directions | across the whole prompt, causal |

---

## 8. Where to look in the debugger

| Breakpoint | Inspect |
|---|---|
| [Q:1977](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1977) | `vision_positions[:, 0, 0:34]`, `rope_deltas` |
| [Q:1987](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1987) | `position_ids.shape` → `[4, 1, 1038]` |
| [Q:1352](.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L1352) | `position_ids[:, 0, -1]`: last column (prefill) vs the single column (decode) |
| [G:1285](.venv/lib/python3.12/site-packages/transformers/generation/utils.py#L1285) | `next_position_ids`: the "+1" column being appended |

Useful one-liners in the Debug Console:
```python
mm_token_type_ids.unique(return_counts=True)   # (0=text, 1=image) → (30, 1008)
vision_positions[:, 0, 4:28]                   # full first row of image 1
position_ids[..., -1]                          # current last column
```
