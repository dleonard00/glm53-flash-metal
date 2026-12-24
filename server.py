#!/usr/bin/env python3
"""
glm53-flash-metal — Bare-Metal C++20 / Metal 4.1 Server for GLM-5.3-Flash-MLX-oQ4-MTP
100% mathematically lossless:
  - Native 4/5/6/8-bit MLX affine weights (group_size=64) + LimitedSwiGLU(10.0)
  - Exact mHC (hc_mult=4), 34-layer KDA linear attention, 11-layer NoPE MLA-DSA (index_kpool=4)
  - Bundled MTP with Q4 draft head + prompt priming + Zero-Cost PLD + Leviathan/Chen T>0
  - Continuous batching: c1 adaptive d=2..4 MTP+PLD; c2..c4 K=1 Batched MTP (2x c4!)
  - Exact 4-token-aligned Prefix Cache (KDA + MLA + MTP snapshots)
  - Native Metal 4.1 24-layer ViT Vision Tower (NAX 64x64x64 Bidirectional FlashAttention)
  - OpenAI /v1/chat/completions + Anthropic /v1/messages + /v1/models + /health
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import io
import json
import math
import os
import queue
import signal
import sys
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from transformers import PreTrainedTokenizerFast

# ---- GLM-5.3 Special Token IDs ----
EOS_IDS = {154820, 154827, 154829}
THINK_START_ID = 154841
THINK_END_ID = 154842
IMAGE_TOKEN_ID = 154854

# ---- Exact Glm5NextImageProcessor (matches mlx_vlm/models/glm5_next/processing.py 100%) ----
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
    # [3, grid_h//2, 2, 14, grid_w//2, 2, 14] -> [grid_h//2, grid_w//2, 2, 2, 14, 14, 3]
    p = arr.reshape(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    p = p.transpose(1, 4, 2, 5, 3, 6, 0)  # [gh//2, gw//2, 2, 2, 14, 14, 3]
    # Duplicate across temporal=2 -> [N_patches, 2, 14, 14, 3] -> [N_patches, 1176]
    p = np.broadcast_to(p[:, :, :, :, None, :, :, :], (grid_h // merge, grid_w // merge, merge, merge, temporal, patch, patch, 3))
    p = np.ascontiguousarray(p.reshape(grid_h * grid_w, temporal * patch * patch * 3), dtype=np.float32)

    # Round-to-nearest-even FP32 -> BF16 (uint16)
    u32 = p.view(np.uint32)
    u32_r = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = np.ascontiguousarray((u32_r >> np.uint32(16)).astype(np.uint16))
    return bf16, grid_h, grid_w


# ---- ctypes Binding to libglm53_flash_metal.dylib ----
class Glm53Native:
    def __init__(self, dylib_path: str):
        lib = ctypes.CDLL(dylib_path)
        self.lib = lib
        lib.glm53_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
        lib.glm53_init.restype = ctypes.c_void_p
        lib.glm53_destroy.argtypes = [ctypes.c_void_p]
        lib.glm53_has_mtp.argtypes = [ctypes.c_void_p]
        lib.glm53_has_mtp.restype = ctypes.c_int
        lib.glm53_has_vision.argtypes = [ctypes.c_void_p]
        lib.glm53_has_vision.restype = ctypes.c_int
        lib.glm53_num_slots.argtypes = [ctypes.c_void_p]
        lib.glm53_num_slots.restype = ctypes.c_uint32
        lib.glm53_encode_vision.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32, ctypes.c_uint32]
        lib.glm53_encode_vision.restype = ctypes.c_uint32
        lib.glm53_prefill_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.glm53_prefill_slot.restype = ctypes.c_int32
        lib.glm53_prefill_batch_cold.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ]
        lib.glm53_prefill_batch_cold.restype = ctypes.c_int32
        lib.glm53_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ]
        lib.glm53_step_c1.restype = ctypes.c_int32
        lib.glm53_step_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.glm53_step_batch_ar.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.glm53_step_batch_k2.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.glm53_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.glm53_get_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]


@dataclass
class GenRequest:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    stop_strings: List[str]
    image_data: Optional[Tuple[np.ndarray, int, int]]  # (patches_bf16, grid_h, grid_w)
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    cancelled: bool = False
    # Runtime state owned by worker thread
    slot: int = -1
    anchor: int = -1
    generated: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    in_think: bool = True
    prev_text: str = ""
    all_gen_ids: List[int] = field(default_factory=list)


class EngineWorker:
    def __init__(self, native: Glm53Native, handle: int, tokenizer: PreTrainedTokenizerFast,
                 mtp_depth: int = 3, use_q4_head: bool = True, enable_pld: bool = True, batch_k: int = 2):
        self.native = native
        self.handle = handle
        self.tok = tokenizer
        self.mtp_depth = mtp_depth
        self.use_q4_head = use_q4_head
        self.enable_pld = enable_pld
        self.batch_k = batch_k
        self.num_slots = int(native.lib.glm53_num_slots(handle))
        self.pending: "queue.Queue[GenRequest]" = queue.Queue()
        self.active: List[GenRequest] = []
        self.free_slots: List[int] = list(range(self.num_slots))
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, req: GenRequest):
        self.pending.put(req)

    def shutdown(self):
        self.stop_evt.set()
        self.thread.join(timeout=5.0)

    def _emit_token(self, req: GenRequest, tok_id: int) -> bool:
        """Fast GPU-worker-side token emission (zero tokenizer decode on the GPU thread!)."""
        if req.cancelled:
            return True
        if tok_id in EOS_IDS:
            self._finish(req, "stop")
            return True

        req.generated += 1
        if tok_id == THINK_END_ID and req.in_think:
            req.in_think = False
            req.loop.call_soon_threadsafe(
                req.out_q.put_nowait,
                ("think_end", "", 0, req.prompt_tokens, req.cached_tokens, req.generated),
            )
            if req.generated >= req.max_tokens:
                self._finish(req, "length")
                return True
            return False

        kind = "reasoning" if req.in_think else "content"
        req.loop.call_soon_threadsafe(
            req.out_q.put_nowait,
            ("tok", kind, tok_id, req.prompt_tokens, req.cached_tokens, req.generated),
        )
        if req.generated >= req.max_tokens:
            self._finish(req, "length")
            return True
        return False

    def _finish(self, req: GenRequest, reason: str):
        req.loop.call_soon_threadsafe(
            req.out_q.put_nowait,
            ("done", reason, "", req.prompt_tokens, req.cached_tokens, req.generated),
        )

    def _admit_pending(self):
        if not self.free_slots:
            return
        batch: List[GenRequest] = []
        cap = len(self.free_slots)
        while len(batch) < cap:
            try:
                req = self.pending.get_nowait()
            except queue.Empty:
                break
            if not req.cancelled:
                batch.append(req)
        if not batch:
            return

        # TokGuard micro-burst coalescing (<= 0.8 ms idle probe, <= 2.0 ms burst drain) for simultaneous c4/c8 cold bursts!
        if not self.active and len(batch) < cap and batch[0].image_data is None and len(batch[0].prompt_ids) < 256:
            deadline = time.perf_counter() + 0.0008
            while len(batch) < cap:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt = self.pending.get(timeout=rem)
                    if not nxt.cancelled:
                        batch.append(nxt)
                        deadline = min(deadline + 0.0012, time.perf_counter() + 0.0012)
                except queue.Empty:
                    break

        # Fast path: Multi-Slot Cold Burst Prefill (1 weight sweep across simultaneous short uncached text prompts!)
        if (
            len(batch) >= 2
            and all(r.image_data is None and len(r.prompt_ids) < 256 for r in batch)
            and sum(len(r.prompt_ids) for r in batch) <= 4096
        ):
            nb = len(batch)
            slots_use = [self.free_slots.pop(0) for _ in range(nb)]
            slots_c = (ctypes.c_uint32 * nb)(*slots_use)
            flat_ids: List[int] = []
            lens_list: List[int] = []
            for req in batch:
                req.prompt_tokens = len(req.prompt_ids)
                flat_ids.extend(req.prompt_ids)
                lens_list.append(len(req.prompt_ids))
            flat_c = (ctypes.c_int32 * len(flat_ids))(*flat_ids)
            lens_c = (ctypes.c_uint32 * nb)(*lens_list)
            temps_c = (ctypes.c_float * nb)(*[float(r.temperature) for r in batch])
            topps_c = (ctypes.c_float * nb)(*[float(r.top_p) for r in batch])
            topks_c = (ctypes.c_int32 * nb)(*[int(r.top_k) for r in batch])
            seeds_c = (ctypes.c_uint64 * nb)(*[int(r.seed) for r in batch])
            firsts_c = (ctypes.c_int32 * nb)()
            rc = int(self.native.lib.glm53_prefill_batch_cold(
                self.handle, slots_c, flat_c, lens_c, nb,
                temps_c, topps_c, topks_c, seeds_c, 1, firsts_c,
            ))
            if rc == 0:
                for i, (slot, req) in enumerate(zip(slots_use, batch)):
                    req.slot = slot
                    req.cached_tokens = 0
                    first_tok = int(firsts_c[i])
                    req.anchor = first_tok
                    if self._emit_token(req, first_tok):
                        self.free_slots.append(slot)
                    else:
                        self.active.append(req)
                return
            for slot in reversed(slots_use):
                self.free_slots.insert(0, slot)

        for req in batch:
            slot = self.free_slots.pop(0)
            req.slot = slot

            prompt_ids = list(req.prompt_ids)
            has_vis = 0
            if req.image_data is not None:
                patches_u16, gh, gw = req.image_data
                ptr = patches_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                n_merged = int(self.native.lib.glm53_encode_vision(self.handle, ptr, gh, gw))
                if n_merged > 0:
                    expanded: List[int] = []
                    replaced = False
                    for tid in prompt_ids:
                        if tid == IMAGE_TOKEN_ID and not replaced:
                            expanded.extend([IMAGE_TOKEN_ID] * n_merged)
                            replaced = True
                        else:
                            expanded.append(tid)
                    prompt_ids = expanded
                    has_vis = 1

            req.prompt_tokens = len(prompt_ids)
            arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            cached = ctypes.c_uint32(0)
            first_tok = int(self.native.lib.glm53_prefill_slot(
                self.handle, slot, arr, len(prompt_ids),
                float(req.temperature), float(req.top_p), int(req.top_k), ctypes.c_uint64(req.seed),
                1, 1, has_vis, ctypes.byref(cached),
            ))
            req.cached_tokens = int(cached.value)
            req.anchor = first_tok

            if self._emit_token(req, first_tok):
                self.free_slots.append(slot)
            else:
                self.active.append(req)

    def _run(self):
        out_buf = (ctypes.c_int32 * 8)()
        slots_c = (ctypes.c_uint32 * 8)()
        anchors_c = (ctypes.c_int32 * 8)()
        t0_c = (ctypes.c_int32 * 8)()
        t1_c = (ctypes.c_int32 * 8)()
        tflat_c = (ctypes.c_int32 * 32)()
        cnt_c = (ctypes.c_int32 * 8)()

        while not self.stop_evt.is_set():
            if not self.active:
                try:
                    req = self.pending.get(timeout=0.05)
                    self.pending.put(req)
                except queue.Empty:
                    continue
            self._admit_pending()
            if not self.active:
                continue

            # Drop cancelled requests
            still = []
            for req in self.active:
                if req.cancelled:
                    self.free_slots.append(req.slot)
                else:
                    still.append(req)
            self.active = still
            if not self.active:
                continue

            if len(self.active) == 1:
                req = self.active[0]
                n_em = int(self.native.lib.glm53_step_c1(
                    self.handle, req.slot, req.anchor, self.mtp_depth,
                    1 if self.use_q4_head else 0,
                    1 if self.enable_pld else 0,
                    out_buf, 8,
                ))
                done = False
                for i in range(n_em):
                    tok_i = int(out_buf[i])
                    req.anchor = tok_i
                    if self._emit_token(req, tok_i):
                        done = True
                        break
                if done:
                    self.free_slots.append(req.slot)
                    self.active.clear()
            else:
                n = len(self.active)
                all_greedy = all(r.temperature <= 1e-6 for r in self.active)
                for i, req in enumerate(self.active):
                    slots_c[i] = req.slot
                    anchors_c[i] = req.anchor
                if self.batch_k == 0:
                    self.native.lib.glm53_step_batch_ar(
                        self.handle, slots_c, anchors_c, n, t0_c, t1_c, cnt_c,
                    )
                    per_toks = [[int(t0_c[i])] for i in range(n)]
                elif self.batch_k >= 2:
                    self.native.lib.glm53_step_batch_k2(
                        self.handle, slots_c, anchors_c, n,
                        1 if self.use_q4_head else 0, tflat_c, cnt_c,
                    )
                    per_toks = [[int(tflat_c[4 * i + j]) for j in range(int(cnt_c[i]))] for i in range(n)]
                else:
                    self.native.lib.glm53_step_batch(
                        self.handle, slots_c, anchors_c, n,
                        1 if self.use_q4_head else 0, t0_c, t1_c, cnt_c,
                    )
                    per_toks = [[int(t0_c[i])] + ([int(t1_c[i])] if int(cnt_c[i]) >= 2 else []) for i in range(n)]
                next_active = []
                for i, req in enumerate(self.active):
                    done = False
                    for tok_i in per_toks[i]:
                        req.anchor = tok_i
                        if self._emit_token(req, tok_i):
                            done = True
                            break
                    if done:
                        self.free_slots.append(req.slot)
                    else:
                        next_active.append(req)
                self.active = next_active


# ---- FastAPI Application ----
app = FastAPI(title="glm53-flash-metal")
WORKER: Optional[EngineWorker] = None
TOKENIZER: Optional[PreTrainedTokenizerFast] = None
MODEL_NAME: str = "GLM-5.3-Flash-MLX-oQ4-MTP"
NATIVE: Optional[Glm53Native] = None
HANDLE: Optional[int] = None


def extract_messages_and_image(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Optional[Tuple[np.ndarray, int, int]]]:
    """Normalize OpenAI/Anthropic messages & preprocess first image if present."""
    img_data = None
    norm_msgs = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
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
                    if img_data is None and url:
                        img_data = preprocess_glm53_image(load_pil_image(url))
                    new_parts.append({"type": "image"})
                elif ptype == "image":
                    src = part.get("source", {})
                    if img_data is None and isinstance(src, dict) and src.get("type") == "base64":
                        raw = base64.b64decode(src.get("data", ""))
                        img_data = preprocess_glm53_image(Image.open(io.BytesIO(raw)).convert("RGB"))
                    new_parts.append({"type": "image"})
                else:
                    new_parts.append(part)
            norm_msgs.append({"role": role, "content": new_parts})
        else:
            norm_msgs.append({"role": role, "content": content})
    return norm_msgs, img_data


def build_prompt_ids(messages: List[Dict[str, Any]]) -> Tuple[List[int], Optional[Tuple[np.ndarray, int, int]]]:
    norm_msgs, img_data = extract_messages_and_image(messages)
    rendered = TOKENIZER.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
    ids = TOKENIZER.encode(rendered, add_special_tokens=False)
    return ids, img_data


@app.get("/health")
async def health():
    c, prop, acc, em, pld = [ctypes.c_uint64(0) for _ in range(5)]
    dm, vm = ctypes.c_double(0.0), ctypes.c_double(0.0)
    if NATIVE and HANDLE:
        NATIVE.lib.glm53_get_stats(HANDLE, ctypes.byref(c), ctypes.byref(prop), ctypes.byref(acc),
                                   ctypes.byref(em), ctypes.byref(pld), ctypes.byref(dm), ctypes.byref(vm))
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "engine": "glm53-flash-metal",
        "mtp_cycles": c.value,
        "mtp_accept_pct": round(100.0 * acc.value / prop.value, 1) if prop.value else 0.0,
        "mtp_mean_emit": round(em.value / c.value, 2) if c.value else 1.0,
        "pld_hits": pld.value,
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_NAME,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "glm53-flash-metal",
        }],
    }


async def _iter_decoded_events(out_q: asyncio.Queue, stop_strings: List[str], gen_req: GenRequest):
    """Async incremental detokenizer running on the event loop (never stalls the GPU worker!)."""
    seg_ids: List[int] = []
    prev_text = ""
    while True:
        ev, kind, payload, pt, ct, gt = await out_q.get()
        if ev == "think_end":
            seg_ids.clear()
            prev_text = ""
            continue
        if ev == "tok":
            seg_ids.append(int(payload))
            full = TOKENIZER.decode(seg_ids, skip_special_tokens=False)
            delta = full[len(prev_text):]
            if delta and not delta.endswith("\ufffd"):
                prev_text = full
                yield ("delta", kind, delta, pt, ct, gt)
            if stop_strings and kind == "content":
                for s in stop_strings:
                    if s and full.endswith(s):
                        gen_req.cancelled = True
                        yield ("done", "stop", "", pt, ct, gt)
                        return
        elif ev == "done":
            # Flush any trailing UTF-8 fragment
            if seg_ids:
                full = TOKENIZER.decode(seg_ids, skip_special_tokens=False)
                delta = full[len(prev_text):]
                if delta:
                    yield ("delta", "content", delta, pt, ct, gt)
            yield ("done", kind, "", pt, ct, gt)
            return


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    if not messages:
        raise HTTPException(status_code=400, detail="messages required")
    stream = bool(body.get("stream", False))
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
    temperature = float(body.get("temperature", 0.0) or 0.0)
    top_p = float(body.get("top_p", 1.0) or 1.0)
    top_k = int(body.get("top_k", 0) or 0)
    seed = int(body.get("seed", int(time.time_ns() & 0xFFFFFFFF)) if temperature > 0 else 42)
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]

    prompt_ids, img_data = build_prompt_ids(messages)
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()

    gen_req = GenRequest(
        req_id=req_id,
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        stop_strings=stop,
        image_data=img_data,
        loop=loop,
        out_q=out_q,
    )
    WORKER.submit(gen_req)

    if stream:
        async def sse_gen():
            try:
                first = True
                async for ev, kind, delta, pt, ct, gt in _iter_decoded_events(out_q, stop, gen_req):
                    if ev == "delta":
                        d_obj: Dict[str, Any] = {}
                        if first:
                            d_obj["role"] = "assistant"
                            first = False
                        if kind == "reasoning":
                            d_obj["reasoning_content"] = delta
                        else:
                            d_obj["content"] = delta
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_NAME,
                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    elif ev == "done":
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_NAME,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": kind}],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": gt,
                                "total_tokens": pt + gt,
                                "prompt_tokens_details": {"cached_tokens": ct},
                            },
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            except asyncio.CancelledError:
                gen_req.cancelled = True
                raise

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    finish_reason = "length"
    pt = ct = gt = 0
    async for ev, kind, delta, pt, ct, gt in _iter_decoded_events(out_q, stop, gen_req):
        if ev == "delta":
            if kind == "reasoning":
                reasoning_parts.append(delta)
            else:
                content_parts.append(delta)
        elif ev == "done":
            finish_reason = kind
            break

    msg: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    return JSONResponse({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": gt,
            "total_tokens": pt + gt,
            "prompt_tokens_details": {"cached_tokens": ct},
        },
    })


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    body = await request.json()
    messages = list(body.get("messages", []))
    sys_prompt = body.get("system")
    if sys_prompt:
        if isinstance(sys_prompt, list):
            sys_text = "\n".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
        else:
            sys_text = str(sys_prompt)
        messages = [{"role": "system", "content": sys_text}] + messages
    max_tokens = int(body.get("max_tokens", 1024))
    temperature = float(body.get("temperature", 0.0) or 0.0)
    top_p = float(body.get("top_p", 1.0) or 1.0)
    top_k = int(body.get("top_k", 0) or 0)
    stop = body.get("stop_sequences") or []
    stream = bool(body.get("stream", False))

    prompt_ids, img_data = build_prompt_ids(messages)
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()

    gen_req = GenRequest(
        req_id=msg_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k,
        seed=42 if temperature <= 0 else int(time.time_ns() & 0xFFFFFFFF),
        stop_strings=stop, image_data=img_data, loop=loop, out_q=out_q,
    )
    WORKER.submit(gen_req)

    if not stream:
        r_parts, c_parts = [], []
        pt = ct = gt = 0
        reason = "max_tokens"
        async for ev, kind, delta, pt, ct, gt in _iter_decoded_events(out_q, stop, gen_req):
            if ev == "delta":
                (r_parts if kind == "reasoning" else c_parts).append(delta)
            elif ev == "done":
                reason = "end_turn" if kind == "stop" else "max_tokens"
                break
        blocks = []
        if r_parts:
            blocks.append({"type": "thinking", "thinking": "".join(r_parts)})
        blocks.append({"type": "text", "text": "".join(c_parts)})
        return JSONResponse({
            "id": msg_id, "type": "message", "role": "assistant", "model": MODEL_NAME,
            "content": blocks, "stop_reason": reason,
            "usage": {"input_tokens": pt, "output_tokens": gt, "cache_read_input_tokens": ct},
        })

    async def anth_sse():
        yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'model': MODEL_NAME, 'content': []}})}\n\n"
        cur_kind = None
        blk_idx = -1
        pt = ct = gt = 0
        reason = "max_tokens"
        async for ev, kind, delta, pt, ct, gt in _iter_decoded_events(out_q, stop, gen_req):
            if ev == "delta":
                btype = "thinking" if kind == "reasoning" else "text"
                if btype != cur_kind:
                    if blk_idx >= 0:
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1
                    cur_kind = btype
                    blk = {"type": btype, btype: ""}
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': blk_idx, 'content_block': blk})}\n\n"
                d = {"type": "thinking_delta", "thinking": delta} if btype == "thinking" else {"type": "text_delta", "text": delta}
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': blk_idx, 'delta': d}, ensure_ascii=False)}\n\n"
            elif ev == "done":
                reason = "end_turn" if kind == "stop" else "max_tokens"
                if blk_idx >= 0:
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': reason}, 'usage': {'output_tokens': gt}})}\n\n"
                yield "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                break

    return StreamingResponse(anth_sse(), media_type="text/event-stream")


@app.post("/v1/completions")
async def openai_completions(request: Request):
    body = await request.json()
    raw_prompt = body.get("prompt", "")
    if isinstance(raw_prompt, list):
        if raw_prompt and isinstance(raw_prompt[0], int):
            prompt_ids = [int(x) for x in raw_prompt]
        else:
            prompt_ids = list(TOKENIZER.encode(str(raw_prompt[0]) if raw_prompt else "", add_special_tokens=True))
    else:
        prompt_ids = list(TOKENIZER.encode(str(raw_prompt), add_special_tokens=True))
    if not prompt_ids:
        prompt_ids = [154822]

    max_tokens = int(body.get("max_tokens") or 256)
    temperature = float(body.get("temperature", 0.6))
    top_p = float(body.get("top_p", 0.95))
    top_k = int(body.get("top_k", 40 if temperature > 0 else 1))
    seed = int(body.get("seed") if body.get("seed") is not None else int(time.time_ns() & 0xFFFFFFFF))
    stream = bool(body.get("stream", False))
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]

    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()
    cmpl_id = f"cmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    gen_req = GenRequest(
        req_id=cmpl_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
        stop_strings=stop, image_data=None, loop=loop, out_q=out_q, in_think=False,
    )
    WORKER.submit(gen_req)

    if not stream:
        parts: List[str] = []
        pt = ct = gt = 0
        reason = "length"
        async for ev, kind, delta, pt, ct, gt in _iter_decoded_events(out_q, stop, gen_req):
            if ev == "delta":
                parts.append(delta)
            elif ev == "done":
                reason = kind
                break
        return JSONResponse({
            "id": cmpl_id, "object": "text_completion", "created": created, "model": MODEL_NAME,
            "choices": [{"index": 0, "text": "".join(parts), "logprobs": None, "finish_reason": reason}],
            "usage": {"prompt_tokens": pt, "completion_tokens": gt, "total_tokens": pt + gt,
                      "prompt_tokens_details": {"cached_tokens": ct}},
        })

    async def cmpl_sse():
        pt = ct = gt = 0
        reason = "length"
        async for ev, kind, delta, pt, ct, gt in _iter_decoded_events(out_q, stop, gen_req):
            if ev == "delta" and delta:
                chunk = {
                    "id": cmpl_id, "object": "text_completion", "created": created, "model": MODEL_NAME,
                    "choices": [{"index": 0, "text": delta, "logprobs": None, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            elif ev == "done":
                reason = kind
                end_chunk = {
                    "id": cmpl_id, "object": "text_completion", "created": created, "model": MODEL_NAME,
                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": reason}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": gt, "total_tokens": pt + gt,
                              "prompt_tokens_details": {"cached_tokens": ct}},
                }
                yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                break

    return StreamingResponse(cmpl_sse(), media_type="text/event-stream")


def main():
    global WORKER, TOKENIZER, MODEL_NAME, NATIVE, HANDLE
    ap = argparse.ArgumentParser(description="glm53-flash-metal bare-metal server")
    ap.add_argument("--model", required=True, help="Path to GLM-5.3-Flash-MLX-oQ4-MTP checkpoint")
    ap.add_argument("--model-name", default="GLM-5.3-Flash-MLX-oQ4-MTP")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=11234)
    ap.add_argument("--max-ctx", type=int, default=20480)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--mtp-depth", type=int, default=4)
    ap.add_argument("--batch-k", type=int, default=2, help="Batched c2..c8 MTP depth (0=AR, 1=K1, 2=Concave HETERO_BATCH R* optimal)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-pld", action="store_true")
    args = ap.parse_args()

    MODEL_NAME = args.model_name
    root = Path(__file__).resolve().parent
    dylib = str(root / "build" / "libglm53_flash_metal.dylib")
    metallib = str(root / "build" / "glm53_flash.metallib")

    t0 = time.perf_counter()
    model_path = Path(args.model)
    tok_box: List[Any] = [None, None]
    def _load_tok():
        try:
            tok_box[0] = PreTrainedTokenizerFast(
                tokenizer_file=str(model_path / "tokenizer.json"),
                chat_template=(model_path / "chat_template.jinja").read_text(),
            )
        except Exception as exc:
            tok_box[1] = exc
    tok_th = threading.Thread(target=_load_tok, daemon=True)
    tok_th.start()

    NATIVE = Glm53Native(dylib)
    HANDLE = NATIVE.lib.glm53_init(
        str(model_path).encode(), metallib.encode(),
        args.max_ctx, 1, 0 if args.no_vision else 1, args.slots,
    )
    tok_th.join()
    if tok_box[1] is not None:
        raise tok_box[1]
    TOKENIZER = tok_box[0]
    if not HANDLE:
        sys.exit("FATAL: glm53_init failed")

    WORKER = EngineWorker(NATIVE, HANDLE, TOKENIZER, mtp_depth=args.mtp_depth,
                          use_q4_head=True, enable_pld=not args.no_pld, batch_k=args.batch_k)
    print(f"[server] Ready on http://{args.host}:{args.port} in {time.perf_counter() - t0:.2f}s "
          f"(slots={args.slots}, mtp_depth={args.mtp_depth}, batch_k={args.batch_k}, vision={not args.no_vision})", flush=True)

    def _cleanup(*_):
        if WORKER:
            WORKER.shutdown()
        if NATIVE and HANDLE:
            NATIVE.lib.glm53_destroy(HANDLE)
        os._exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
