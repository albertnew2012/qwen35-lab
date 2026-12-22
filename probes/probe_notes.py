"""Is the answer written FROM the thinking notes? Edit the notes, keep the image,
teacher-force the edited notes + </think>, and see whether the answer follows.

Notes come from tmp/think_stderr.txt (the greedy --think run on f_044.jpg).

Run from the repo root:  .venv/bin/python probes/probe_notes.py [1 2 3 4]   (no numbers = all)
Debug: launch config "07 - PROBE - edit the thinking notes, regenerate the answer".
"""
import os
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
t0 = time.time()
M = "Qwen3.5-4B"
IMG = Image.open("data/frames/f_044.jpg").convert("RGB")
Q = "describe the road and traffic condition, what you should pay attention when you are the driver"

log = open("tmp/think_stderr.txt").read()
notes = log.split("---\n", 1)[1].split("\n  --- answer ---")[0].strip()

LANE_LINE = "There is a black car directly ahead in the same lane."
assert LANE_LINE in notes
VARIANTS = {
    "1 original notes": notes,
    "2 'black car' -> 'red car' in notes": notes.replace("black car", "red car"),
    "3 lane line moved to left lane": notes.replace(
        LANE_LINE, "There is a black car in the lane to the left, next to the white cars."),
}
# 4: move the black car to the left lane EVERYWHERE the notes place it in front
EDITS = [
    (LANE_LINE, "There is a black car in the lane to the left, next to the white cars."),
    ("The car ahead is moving in the same direction.", "The black car is in the left lane, moving in the same direction."),
    ("Keep a safe distance from the black car in front.", "Watch the black car in the left lane; it may change lanes."),
    ("Mention the cars ahead (black car, white cars to the left)", "Mention the cars in the left lane (black car, white cars)"),
    ("Maintain safe following distance from the black car.", "Watch the black car in the left lane."),
    ('"black car ahead,"', '"black car in the left lane,"'),
]
n4 = notes
for old, new in EDITS:
    assert old in n4, old
    n4 = n4.replace(old, new)
VARIANTS["4 every location mention moved to left lane"] = n4

import sys
wanted = " ".join(sys.argv[1:]).split()  # the VS Code prompt passes "2 4" as ONE argument
if wanted:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k[0] in wanted}

proc = AutoProcessor.from_pretrained(M)
tok = proc.tokenizer
model = AutoModelForImageTextToText.from_pretrained(
    M, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
prompt = proc.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True)  # ends "<think>\n"

for name, n in VARIANTS.items():
    text = prompt + n + "\n</think>\n\n"  # same layout the template uses for a finished thought
    inputs = proc(text=[text], images=[IMG], return_tensors="pt",
                  size={"shortest_edge": 4096, "longest_edge": 4_194_304}).to(model.device)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    ans = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    lines = [l.strip() for l in ans.splitlines() if " car" in l or "vehicle" in l][:2]
    print(f"\n[{name}]  notes mention 'black car' {n.count('black car')}x, 'red car' {n.count('red car')}x")
    for l in lines:
        print("   ", l)
print(f"\n({time.time() - t0:.0f}s)")
