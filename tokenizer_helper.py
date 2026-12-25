#!/usr/bin/env python3
"""Lightweight prompt-only GLM-5.3-Flash chat template + tokenizer + ViT image preprocessor sidecar.
Called ONCE per request before prefill (never touched during decode or SSE streaming -> 0% Python/GIL on decode!).
Supports OpenAI /v1/chat/completions (text + vision), OpenAI /v1/completions, and Anthropic /v1/messages (text + vision).
"""
import base64
import contextlib
import hashlib
import io
import json
import math
import os
import sys
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from PIL import Image
from transformers import PreTrainedTokenizerFast

TOK_BOS_FALLBACK = 154822
TOK_THINK_OPEN = 154841

# Exact Glm5NextImageProcessor constants (matches mlx_vlm/models/glm5_next/processing.py 100%)
IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]


def smart_resize(
    num_frames: int,
    height: int,
    width: int,
    temporal_factor: int = 2,
    factor: int = 28,
    min_pixels: int = 16,
    max_pixels: int = 8000,
) -> Tuple[int, int]:
    pixels_per_token = temporal_factor * (factor ** 2)
    min_p = min_pixels * pixels_per_token
    max_p = max_pixels * pixels_per_token

    def align(val: int) -> int:
        return math.ceil(val / factor) * factor

    aligned_frames = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    aligned_h = align(height)
    aligned_w = align(width)
    pixels = aligned_frames * aligned_h * aligned_w
    if pixels < min_p:
        scale = math.sqrt(min_p / (num_frames * height * width))
        aligned_h = align(max(1, math.ceil(height * scale)))
        aligned_w = align(max(1, math.ceil(width * scale)))
        pixels = aligned_frames * aligned_h * aligned_w
    if pixels > max_p:
        low, high = 1, height
        best = (factor, factor)
        while low <= high:
            content_h = (low + high) // 2
            content_w = max(1, math.floor(width * content_h / height))
            cand = (align(content_h), align(content_w))
            if aligned_frames * cand[0] * cand[1] <= max_p:
                best = cand
                low = content_h + 1
            else:
                high = content_h - 1
        aligned_h, aligned_w = best
    return aligned_h, aligned_w


def load_pil_image(url_or_path: str) -> Image.Image:
    if url_or_path.startswith("data:"):
        _, b64 = url_or_path.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if url_or_path.startswith(("http://", "https://")):
        with urllib.request.urlopen(url_or_path, timeout=15) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    if url_or_path.startswith("file://"):
        url_or_path = url_or_path[7:]
    return Image.open(url_or_path).convert("RGB")


def preprocess_glm53_image(img: Image.Image, max_image_tokens: int = 8000) -> Tuple[np.ndarray, int, int]:
    """Return (patches_bf16_u16 [N_patches, 1176], grid_h, grid_w) in exact [2, 14, 14, 3] layout."""
    patch = 14
    merge = 2
    temporal = 2
    factor = patch * merge
    w, h = img.size
    target_h, target_w = smart_resize(temporal, h, w, temporal_factor=temporal, factor=factor,
                                      min_pixels=16, max_pixels=max_image_tokens)
    pixels_per_token = temporal * (factor ** 2)
    scale = min(target_h / h, target_w / w)
    if temporal * h * w >= 16 * pixels_per_token:
        scale = min(1.0, scale)
    content_h = max(1, min(target_h, math.floor(h * scale)))
    content_w = max(1, min(target_w, math.floor(w * scale)))
    if (content_w, content_h) != (w, h):
        img = img.resize((content_w, content_h), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)  # [3, H, W]
    if content_h < target_h or content_w < target_w:
        arr = np.pad(arr, ((0, 0), (0, target_h - content_h), (0, target_w - content_w)))
    arr = (arr * (1.0 / 255.0) - IMAGE_MEAN) / IMAGE_STD

    grid_h, grid_w = target_h // patch, target_w // patch
    p = arr.reshape(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    p = p.transpose(1, 4, 2, 5, 3, 6, 0)  # [gh//2, gw//2, 2, 2, 14, 14, 3]
    p = np.broadcast_to(p[:, :, :, :, None, :, :, :], (grid_h // merge, grid_w // merge, merge, merge, temporal, patch, patch, 3))
    p = np.ascontiguousarray(p.reshape(grid_h * grid_w, temporal * patch * patch * 3), dtype=np.float32)

    u32 = p.view(np.uint32)
    u32_r = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = np.ascontiguousarray((u32_r >> np.uint32(16)).astype(np.uint16))
    return bf16, grid_h, grid_w


def _normalize_tool_calls(tcs: Any) -> List[Dict[str, Any]]:
    norm_tcs: List[Dict[str, Any]] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        tc_copy = dict(tc)
        fn = tc_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            args = fn_copy.get("arguments")
            if isinstance(args, str):
                try:
                    fn_copy["arguments"] = json.loads(args)
                except Exception:
                    fn_copy["arguments"] = {}
            elif args is None:
                fn_copy["arguments"] = {}
            tc_copy["function"] = fn_copy
        norm_tcs.append(tc_copy)
    return norm_tcs


MAX_IMAGES_PER_REQUEST = 32


def extract_messages_and_images(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Tuple[np.ndarray, int, int]]]:
    images_data: List[Tuple[np.ndarray, int, int]] = []
    norm_msgs: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if content is None:
            content = ""
        if isinstance(content, list):
            new_parts = []
            for part in content:
                if not isinstance(part, dict):
                    new_parts.append(part)
                    continue
                ptype = part.get("type", "")
                if ptype == "image_url":
                    url = part.get("image_url", {})
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    if url:
                        if len(images_data) >= MAX_IMAGES_PER_REQUEST:
                            raise ValueError(f"Too many images in request (max {MAX_IMAGES_PER_REQUEST})")
                        images_data.append(preprocess_glm53_image(load_pil_image(url)))
                        new_parts.append({"type": "image"})
                elif ptype == "image":
                    src = part.get("source", {})
                    if isinstance(src, dict):
                        if len(images_data) >= MAX_IMAGES_PER_REQUEST:
                            raise ValueError(f"Too many images in request (max {MAX_IMAGES_PER_REQUEST})")
                        stype = src.get("type", "")
                        if stype == "base64":
                            raw = base64.b64decode(src.get("data", ""))
                            images_data.append(preprocess_glm53_image(Image.open(io.BytesIO(raw)).convert("RGB")))
                            new_parts.append({"type": "image"})
                        elif stype == "url" and src.get("url"):
                            images_data.append(preprocess_glm53_image(load_pil_image(src["url"])))
                            new_parts.append({"type": "image"})
                else:
                    new_parts.append(part)
            nm: Dict[str, Any] = {"role": role, "content": new_parts}
        else:
            nm = {"role": role, "content": content}
        if m.get("tool_calls"):
            nm["tool_calls"] = _normalize_tool_calls(m["tool_calls"])
        if m.get("tool_call_id") is not None:
            nm["tool_call_id"] = m["tool_call_id"]
        if m.get("name") is not None:
            nm["name"] = m["name"]
        if isinstance(m.get("reasoning_content"), str):
            nm["reasoning_content"] = m["reasoning_content"]
        norm_msgs.append(nm)
    return norm_msgs, images_data


def main():
    model_dir = Path(sys.argv[1])
    with contextlib.redirect_stdout(sys.stderr):
        tok = PreTrainedTokenizerFast(
            tokenizer_file=str(model_dir / "tokenizer.json"),
            chat_template=(model_dir / "chat_template.jinja").read_text(),
        )

    MAX_CACHE = 64
    full_cache: "OrderedDict[bytes, tuple[list[int], bool]]" = OrderedDict()
    bpe_prefix_cache: "OrderedDict[bytes, list[int]]" = OrderedDict()

    def encode_with_prefix_lru(rendered: str) -> List[int]:
        if 2048 <= len(rendered) <= 262144:
            # Two-Level \n\n BPE Prefix LRU: split at a clean \n\n boundary so tail-edit 4K/16K prompts tokenize ~30x faster!
            cut = rendered.rfind("\n\n", 0, len(rendered) - 64)
            if cut >= 1024:
                pref = rendered[: cut + 2]
                tail = rendered[cut + 2 :]
                # Verify boundary is clean (tail doesn't start with whitespace/newline that could merge with \n\n!)
                if tail and tail[0] not in (" ", "\t", "\n", "\r"):
                    key = hashlib.blake2b(pref.encode("utf-8"), digest_size=16).digest()
                    p_ids = bpe_prefix_cache.get(key)
                    if p_ids is not None:
                        bpe_prefix_cache.move_to_end(key)
                        return p_ids + list(tok.encode(tail, add_special_tokens=False))
                    p_ids = list(tok.encode(pref, add_special_tokens=False))
                    if len(p_ids) <= 65536:
                        bpe_prefix_cache[key] = p_ids
                        if len(bpe_prefix_cache) > 16:
                            bpe_prefix_cache.popitem(last=False)
                    return p_ids + list(tok.encode(tail, add_special_tokens=False))
        return list(tok.encode(rendered, add_special_tokens=False))
    vis_seq = 0
    pid = os.getpid()

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            if endpoint == "completions":
                temperature = float(body.get("temperature", 0.6))
                top_p = float(body.get("top_p", 0.95))
                top_k = int(body.get("top_k", 40 if temperature > 0.0 else 1))
                max_tokens = int(body.get("max_tokens") or 256)
                seed = int(body.get("seed") if body.get("seed") is not None else (time.time_ns() & 0xFFFFFFFF))
            else:
                temperature = float(body.get("temperature", 0.0) or 0.0)
                top_p = float(body.get("top_p", 1.0) or 1.0)
                top_k = int(body.get("top_k", 0) or 0)
                max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
                seed = int(body.get("seed") if body.get("seed") is not None else (
                    (time.time_ns() & 0xFFFFFFFF) if temperature > 0.0 else 42
                ))

            stream = bool(body.get("stream", False))
            req_model = str(body.get("model") or "GLM-5.3-Flash-MLX-oQ4-MTP")
            stop = body.get("stop_sequences") if endpoint == "anthropic" else body.get("stop")
            if stop is None:
                stop = []
            elif isinstance(stop, str):
                stop = [stop]
            elif not isinstance(stop, list):
                stop = []
            stop = [str(x) for x in stop if x]

            vis_file = ""
            vis_gh = 0
            vis_gw = 0
            vis_images: List[Dict[str, Any]] = []

            if endpoint == "completions":
                raw_prompt = body.get("prompt", "")
                if isinstance(raw_prompt, list):
                    if raw_prompt and isinstance(raw_prompt[0], int):
                        ids = [int(x) for x in raw_prompt]
                    else:
                        ids = list(tok.encode(str(raw_prompt[0]) if raw_prompt else "", add_special_tokens=True))
                else:
                    ids = list(tok.encode(str(raw_prompt), add_special_tokens=True))
                if not ids:
                    ids = [TOK_BOS_FALLBACK]
                starts_in_think = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "\n".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages

                ct_kwargs = body.get("chat_template_kwargs") or {}
                enable_thinking = ct_kwargs.get("enable_thinking", body.get("enable_thinking", True))
                reasoning_effort = ct_kwargs.get("reasoning_effort", body.get("reasoning_effort", "max"))
                if isinstance(body.get("thinking"), dict):
                    t_type = body["thinking"].get("type", "enabled")
                    if t_type == "disabled":
                        enable_thinking = False
                    elif t_type == "enabled":
                        enable_thinking = True
                if reasoning_effort == "none":
                    enable_thinking = False

                tpl_kwargs: Dict[str, Any] = {}
                if reasoning_effort in ("low", "high", "max"):
                    tpl_kwargs["reasoning_effort"] = reasoning_effort
                tools = body.get("tools")
                if tools:
                    tpl_kwargs["tools"] = tools

                norm_msgs, images_data = extract_messages_and_images(messages)
                if images_data:
                    for patches_u16, gh, gw in images_data:
                        vis_seq += 1
                        vf = f"/tmp/glm53_vis_{pid}_{vis_seq}.bin"
                        patches_u16.tofile(vf)
                        vis_images.append({"file": vf, "gh": int(gh), "gw": int(gw)})
                    vis_file = vis_images[0]["file"]
                    vis_gh = vis_images[0]["gh"]
                    vis_gw = vis_images[0]["gw"]
                    rendered = tok.apply_chat_template(
                        norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs
                    )
                    if enable_thinking is False and rendered.endswith("<think>"):
                        rendered = rendered + "</think>"
                    ids = list(tok.encode(rendered, add_special_tokens=False))
                    starts_in_think = bool(ids and ids[-1] == TOK_THINK_OPEN)
                else:
                    cache_raw = json.dumps(
                        [norm_msgs, tpl_kwargs, bool(enable_thinking is not False)],
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    cache_ok = (len(cache_raw) <= 262144)
                    cache_key = hashlib.blake2b(cache_raw.encode("utf-8"), digest_size=16).digest() if cache_ok else b""
                    hit = full_cache.get(cache_key) if cache_ok else None
                    if hit is not None:
                        full_cache.move_to_end(cache_key)
                        ids, starts_in_think = hit
                    else:
                        rendered = tok.apply_chat_template(
                            norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs
                        )
                        if enable_thinking is False and rendered.endswith("<think>"):
                            rendered = rendered + "</think>"
                        ids = encode_with_prefix_lru(rendered)
                        starts_in_think = bool(ids and ids[-1] == TOK_THINK_OPEN)
                        if cache_ok and len(ids) <= 65536:
                            full_cache[cache_key] = (ids, starts_in_think)
                            if len(full_cache) > MAX_CACHE:
                                full_cache.popitem(last=False)

            out = {
                "ok": True,
                "ids": ids,
                "starts_in_think": starts_in_think,
                "stream": stream,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "model": req_model,
                "stop": stop,
                "vis_file": vis_file,
                "vis_gh": vis_gh,
                "vis_gw": vis_gw,
                "vis_images": vis_images,
            }
        except Exception as exc:
            out = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
