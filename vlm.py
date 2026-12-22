#!/usr/bin/env python
"""Ask Qwen3.5-VL about images or a video.

    ./vlm.py photo.jpg
    ./vlm.py clip.mp4 -p "What happens, and when?"
    ./vlm.py a.jpg b.jpg c.jpg -p "What changed between these?"
    ./vlm.py clip.mp4 --frames 32 --think

Images and videos take different code paths inside the model, so the type is
detected from the extension. Mixing a video with images in one call is not
supported -- pass one video, or any number of images.
"""

# Set before transformers is imported, or they have no effect.
#
# USE_HUB_KERNELS=NO -- the `kernels` package otherwise re-validates four
# kernels-community repos against the Hub on EVERY run: ~12 request rounds, zero
# bytes transferred, ~8.5s. Measured on a 256-token answer about one image:
#     NO    startup fast, generation 17.2s, total 27.2s
#     YES   startup +8.5s, generation 14.9s, total 33.4s
# The compiled kernels generate ~13% faster but cannot earn back the startup
# cost until roughly 1000 tokens. Export USE_HUB_KERNELS=YES for long answers.
#
# HF_HUB_DISABLE_PROGRESS_BARS=1 -- hf_xet draws bars on stderr that overwrite
# real output and strand one across your shell prompt.
import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "Qwen3.5-4B"
CACHE = HERE / "frames_cache"

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv", ".ts"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def classify(paths):
    """-> ('video'|'image', paths). Rejects mixed input and unknown extensions."""
    kinds = set()
    for p in paths:
        ext = p.suffix.lower()
        if ext in VIDEO_EXT:
            kinds.add("video")
        elif ext in IMAGE_EXT:
            kinds.add("image")
        else:
            msg = [f"vlm: don't know what {p.name} is (extension {ext or 'none'!r})",
                   f"     images: {' '.join(sorted(IMAGE_EXT))}",
                   f"     videos: {' '.join(sorted(VIDEO_EXT))}"]
            if p.resolve() == Path(__file__).resolve():
                # Launched from VS Code with this script focused, so ${file} was
                # vlm.py. Point at the config that asks for a path instead.
                msg.append('     you pressed F5 with vlm.py focused -- use the'
                           ' "Ask about a file..." config, or focus an image/video first')
            sys.exit("\n".join(msg))
    if kinds == {"video", "image"}:
        sys.exit("vlm: pass one video OR any number of images, not both")
    kind = kinds.pop()
    if kind == "video" and len(paths) > 1:
        sys.exit("vlm: one video at a time")
    return kind, paths


def read_video(path, num_frames, backend, use_cache):
    """Uniformly sample `num_frames` across the whole clip, with an on-disk cache.

    Worth caching: seeking an AV1 stream is slow enough (~77s for 16 frames out
    of li6.mp4) that re-running the same question would otherwise dominate.
    """
    import numpy as np
    from transformers.video_utils import VideoMetadata, load_video

    CACHE.mkdir(exist_ok=True)
    key = CACHE / f"{path.stem}_{int(path.stat().st_mtime)}_{num_frames}f.npz"

    if use_cache and key.exists():
        z = np.load(key, allow_pickle=False)
        meta = VideoMetadata(
            total_num_frames=int(z["total_num_frames"]), fps=float(z["fps"]),
            width=int(z["width"]), height=int(z["height"]), duration=float(z["duration"]),
            video_backend=backend, frames_indices=z["frames_indices"].tolist(),
        )
        return z["frames"], meta

    t0 = time.time()
    out = load_video(str(path), num_frames=num_frames, backend=backend)
    frames, meta = out if isinstance(out, tuple) else (out, None)
    print(f"  decoded {len(frames)} frames in {time.time() - t0:.1f}s", file=sys.stderr)
    if meta is not None:
        np.savez_compressed(
            key, frames=frames, total_num_frames=meta.total_num_frames, fps=meta.fps,
            width=meta.width, height=meta.height, duration=meta.duration,
            frames_indices=np.asarray(meta.frames_indices),
        )
    return frames, meta


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="image file(s), or one video")
    ap.add_argument("-p", "--prompt", default="Describe what you see in detail.")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=None,
                    help="generated-token cap; with --think the reasoning counts too "
                         "(default 512, or 4096 with --think)")
    ap.add_argument("--frames", type=int, default=16,
                    help="frames sampled across a video (default 16; ignored for images)")
    ap.add_argument("--max-pixels", type=int, default=4_194_304,
                    help="total pixel budget; the main lever on speed and VRAM (default 4M)")
    ap.add_argument("--think", action="store_true",
                    help="let the model reason in a <think> block before answering")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--cpu", action="store_true", help="no GPU (slow)")
    ap.add_argument("--backend", default="pyav", help="video decoder (pyav handles AV1)")
    ap.add_argument("--no-cache", action="store_true", help="re-decode instead of using frames_cache/")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the answer")
    args = ap.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 4096 if args.think else 512

    for p in args.paths:
        if not p.exists():
            sys.exit(f"vlm: no such file: {p}")
    kind, paths = classify(args.paths)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging

    # With USE_HUB_KERNELS=NO, GatedDeltaNet logs four "falling back to its
    # reference PyTorch implementation" warnings -- mid-generation, so they splice
    # into the middle of the streamed answer. Expected, and already accounted for
    # in the timings above. Errors still surface.
    hf_logging.set_verbosity_error()

    def note(msg):
        if not args.quiet:
            print(msg, file=sys.stderr)

    # ---- media -> whatever the processor wants for this modality
    media, metadata = {}, None
    if kind == "video":
        frames, metadata = read_video(paths[0], args.frames, args.backend, not args.no_cache)
        if len(frames) == 1:
            # The video path asserts t > temporal_patch_size (2); one frame is an image.
            from PIL import Image
            kind, media = "image", {"images": [Image.fromarray(frames[0])]}
        else:
            media = {"videos": [frames]}
    else:
        from PIL import Image
        media = {"images": [Image.open(p).convert("RGB") for p in paths]}

    n_media = len(media["images"]) if kind == "image" else 1
    content = [{"type": kind} for _ in range(n_media)] + [{"type": "text", "text": args.prompt}]

    note(f"  {kind}: {', '.join(p.name for p in paths)}"
         + (f"  ({len(frames)} frames of {metadata.duration:.0f}s)"
            if kind == "video" and metadata else ""))

    # ---- model
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16,
        device_map="cpu" if args.cpu else "cuda",
        attn_implementation="sdpa",
    ).eval()
    note(f"  loaded {Path(args.model).name} in {time.time() - t0:.1f}s on {model.device}")

    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=args.think,
    )
    kwargs = dict(size={"shortest_edge": 4096, "longest_edge": args.max_pixels})
    if kind == "video":
        # We already sampled in read_video; do_sample_frames=True would resample.
        kwargs.update(do_sample_frames=False, cap_pixels_per_frame=True)
        if metadata is not None:
            # Carries the real fps, which is what turns frame indices into the
            # <N.N seconds> markers the model needs to answer "when".
            kwargs["video_metadata"] = [metadata]

    inputs = processor(text=[text], return_tensors="pt", **media, **kwargs)
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    n_in = inputs["input_ids"].shape[1]

    note(f"  {n_in:,} input tokens -> generating (max {args.max_new_tokens})\n")

    # ---- prefill + decode. Called directly (no thread/streamer) so F11 here
    # steps straight into generate -> _sample -> _prefill, then the decode loop.
    t0 = time.time()
    out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    new_ids = out_ids[0, n_in:]
    answer_ids = new_ids
    if args.think:
        # The prompt ends in "<think>\n", so the output is "reasoning</think>answer".
        # </think> is an added but NOT special token, so skip_special_tokens keeps
        # it; split on its id. Reasoning goes to stderr, so -q > file stays clean.
        end = (new_ids == processor.tokenizer.convert_tokens_to_ids("</think>")).nonzero()
        cut = end[0, 0].item() if len(end) else len(new_ids)
        thought = processor.tokenizer.decode(new_ids[:cut], skip_special_tokens=True).strip()
        note(f"  --- thinking ({cut} tokens) ---\n{thought}\n  --- answer ---")
        if not len(end):
            note(f"  ran out of tokens mid-thought; raise -n (now {args.max_new_tokens})")
        answer_ids = new_ids[cut + 1:]
    print(processor.tokenizer.decode(answer_ids, skip_special_tokens=True).strip())

    n_out = new_ids.shape[0]
    dt = time.time() - t0
    note(f"\n  {n_out} tokens in {dt:.1f}s"
         + (f" | peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
            if torch.cuda.is_available() else ""))


if __name__ == "__main__":
    main()
