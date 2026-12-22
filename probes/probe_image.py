"""Once the notes are written, does the answer still use the image?

A) keep the notes fixed, swap the image (original / gray / another frame), compare answers
B) attention mass from answer tokens to image vs notes, in the full-attention layers

Run from the repo root:  .venv/bin/python probes/probe_image.py [A] [B]   (no letters = both)
Debug: launch config "08 - PROBE - image swap and attention share".
"""
import difflib
import os
import sys
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
t0 = time.time()
PARTS = set(" ".join(sys.argv[1:]).upper().split()) or {"A", "B"}  # VS Code passes "A B" as ONE argument
M = "Qwen3.5-4B"
Q = "describe the road and traffic condition, what you should pay attention when you are the driver"
IMG = Image.open("data/frames/f_044.jpg").convert("RGB")
IMAGES = {
    "original f_044": IMG,
    "plain gray": Image.new("RGB", IMG.size, (128, 128, 128)),
    "other frame f_009": Image.open("data/frames/f_009.jpg").convert("RGB").resize(IMG.size),
}
log = open("tmp/think_stderr.txt").read()
notes = log.split("---\n", 1)[1].split("\n  --- answer ---")[0].strip()

proc = AutoProcessor.from_pretrained(M)
tok = proc.tokenizer
# eager attention: the only implementation that returns attention weights
model = AutoModelForImageTextToText.from_pretrained(
    M, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
prompt = proc.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True)
text = prompt + notes + "\n</think>\n\n"
KW = dict(return_tensors="pt", size={"shortest_edge": 4096, "longest_edge": 4_194_304})

# Answers under the fixed notes. B needs the original-image answer, so it is always made.
answers = {}
for name, img in IMAGES.items():
    if name != "original f_044" and "A" not in PARTS:
        continue
    inputs = proc(text=[text], images=[img], **KW).to(model.device)
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    answers[name] = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

# ---- A) same notes, different image
if "A" in PARTS:
    print("A) same notes, different image -> first 160 answer tokens")
    base = answers["original f_044"].split()
    for name, ans in answers.items():
        words = ans.split()
        sm = difflib.SequenceMatcher(a=base, b=words, autojunk=False)
        changes = [(base[a0:a1], words[b0:b1]) for op, a0, a1, b0, b1 in sm.get_opcodes() if op != "equal"]
        print(f"\n[{name}] {sm.ratio():.0%} of words same as with the original image, {len(changes)} changed spans")
        for old, new in changes[:6]:
            print(f"    {' '.join(old)!r} -> {' '.join(new)!r}")
        for l in [l.strip() for l in ans.splitlines() if " car" in l or "vehicle" in l][:2]:
            print("    car line:", l)

# ---- B) where do answer tokens look?
if "B" in PARTS:
    inputs = proc(text=[text + answers["original f_044"]], images=[IMG], **KW).to(model.device)
    ids = inputs["input_ids"][0]
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)
    pos = torch.arange(len(ids), device=ids.device)
    think_open = (ids == tok.convert_tokens_to_ids("<think>")).nonzero()[-1].item()
    think_close = (ids == tok.convert_tokens_to_ids("</think>")).nonzero()[-1].item()
    regions = {
        "image": ids == model.config.image_token_id,
        "notes": (pos > think_open) & (pos < think_close),
        "answer so far": pos > think_close,
        "token 0 (sink)": pos == 0,
    }
    taken = torch.zeros_like(pos, dtype=torch.bool)
    for m in regions.values():
        taken |= m
    regions["question+template"] = ~taken
    rows = pos > think_close  # queries that produce answer tokens

    # out.attentions holds only the full-attention layers (GatedDeltaNet has no
    # attention matrix); label each with its real index in the 32-layer stack.
    full = [i for i, t in enumerate(model.config.text_config.layer_types) if t == "full_attention"]
    layer_ids = full if len(out.attentions) == len(full) else range(len(out.attentions))

    print("\nB) share of each answer token's attention, averaged over heads and answer tokens")
    print("   token counts: " + ", ".join(f"{k} {int(m.sum())}" for k, m in regions.items()))
    print("   layer  " + "".join(f"{k:>19}" for k in regions))
    shares = []
    for li, att in zip(layer_ids, out.attentions):
        if att is None:
            continue
        a = att[0].float()[:, rows]  # heads, answer rows, all columns
        s = [a[:, :, m].sum(-1).mean().item() for m in regions.values()]
        shares.append(s)
        print(f"   {li:>5}  " + "".join(f"{v:>19.3f}" for v in s))
    mean = torch.tensor(shares).mean(0).tolist()
    print("    mean  " + "".join(f"{v:>19.3f}" for v in mean))
print(f"\n({time.time() - t0:.0f}s)")
