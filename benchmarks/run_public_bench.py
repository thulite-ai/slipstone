#!/usr/bin/env python3
"""
Reproducible public benchmark harness for Slipstone (and any OpenAI-compatible
server such as llama-server). Uses Python 3 standard library only.

All primary throughput metrics (`decode_tps`, `prefill_tps`, `wall_tps`,
`ttft_ms`) are measured on the identical client wall clock across every server.
If a server also reports internal `timings`, those are saved separately as
`server_decode_tps` and `server_prefill_tps` and are never mixed into primary
summary comparisons.

Measures:
  1. Standard public prompt suite (greedy and/or sampled): client TTFT
     (request start to first reasoning or content delta), client decode tok/s,
     wall time, visible answer presence, schema-validated JSON output, and
     stop-sequence enforcement.
  2. Multi-depth Needle-in-a-Haystack (4K / 16K / 64K tokens): client prefill
     tok/s, decode tok/s at depth, and exact needle recovery.
  3. System-prompt KV prefix cache benchmark (independent user turns sharing a
     ~4K-token system prompt): cold vs warm TTFT & speedup.
  4. Concurrent FIFO queue test (3 concurrent requests -> 3 HTTP 200 replies)
     and per-request sampling determinism (`seed` repeatability + divergence).
  5. Continuous GPU memory sampling on Linux (`nvidia-smi` every 0.5 s) for
     true observed peak device VRAM alongside before/after snapshots.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


SUBJECTS = [
    "The archivist", "A gardener", "The ferry captain", "An old clockmaker",
    "The night baker", "A surveyor", "The librarian", "A beekeeper",
]
VERBS = [
    "recorded", "counted", "painted", "measured",
    "repaired", "catalogued", "described", "collected",
]
OBJECTS = [
    "the river stones", "seventeen lanterns", "a row of copper bells",
    "the northern hedges", "two hundred maps", "the harbor tides",
    "a box of letters", "the winter apples",
]
PLACES = [
    "near the mill", "by the east gate", "under the bridge",
    "in the market square", "beside the chapel", "at the lighthouse",
    "on the hill road", "in the old orchard",
]


def deterministic_filler(n_sentences: int) -> list[str]:
    x = 0x2545F4914F6CDD1D
    mask = (1 << 64) - 1
    out = []
    for i in range(n_sentences):
        x ^= (x << 13) & mask
        x ^= (x >> 7) & mask
        x ^= (x << 17) & mask
        s = SUBJECTS[(x >> 0) & 7]
        v = VERBS[(x >> 8) & 7]
        o = OBJECTS[(x >> 16) & 7]
        p = PLACES[(x >> 24) & 7]
        out.append(f"{s} {v} {o} {p} on day {(i % 365) + 1}.")
    return out


def build_needle_prompt(target_tokens: int, code: str) -> str:
    # Each filler sentence averages ~18 tokens across modern BPE tokenizers.
    n_sent = max(32, int((target_tokens - 64) / 18.0))
    lines = deterministic_filler(n_sent)
    lines.insert(len(lines) // 2, f"Remember this carefully: the secret code is {code}.")
    return (
        " ".join(lines)
        + "\n\nWhat is the secret code mentioned in the text above? Answer with the code only."
    )


def build_agent_system_prompt(target_tokens: int = 4096) -> str:
    header = (
        "You are an expert systems programming assistant working on a zero-dependency Rust "
        "GPU inference engine. Follow these repository engineering guidelines carefully:\n"
    )
    n_sent = max(32, int((target_tokens - 128) / 18.0))
    rules = deterministic_filler(n_sent)
    return header + "\n".join(f"- Guideline {i + 1}: {line}" for i, line in enumerate(rules))


def query_gpu_vram_mib() -> int | None:
    if platform.system() != "Linux":
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip()) if out else None
    except Exception:
        return None


def query_hardware_snapshot(sanitize: bool = False) -> dict:
    info: dict = {
        "os": platform.system(),
        "arch": platform.machine(),
    }
    if not sanitize:
        info["platform"] = platform.platform()
    if platform.system() == "Linux":
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                info["gpu"] = parts[0]
                info["driver"] = parts[1]
                info["vram_used_mib"] = int(parts[2])
                info["vram_total_mib"] = int(parts[3])
        except Exception:
            pass
    elif platform.system() == "Darwin":
        try:
            swap = subprocess.check_output(
                ["sysctl", "-n", "vm.swapusage"], text=True, timeout=5
            ).strip()
            info["swapusage"] = swap
        except Exception:
            pass
    return info


class VramMonitor:
    """Samples device-wide GPU VRAM in the background to observe true peak usage."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_mib: int | None = None
        self.samples: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if platform.system() != "Linux":
            return
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample_once(self) -> None:
        v = query_gpu_vram_mib()
        if v is not None:
            self.samples += 1
            if self.peak_mib is None or v > self.peak_mib:
                self.peak_mib = v

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def stop(self) -> dict | None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=3.0)
            self._sample_once()
        if self.peak_mib is None:
            return None
        return {"device_peak_mib": self.peak_mib, "samples": self.samples}


def validate_json_schema(raw_text: str, response_format: dict) -> tuple[bool, bool]:
    """Return (json_object_parsed, json_schema_valid) for simple object schemas."""
    try:
        parsed = json.loads(raw_text.strip())
    except Exception:
        return (False, False)
    if not isinstance(parsed, dict):
        return (False, False)

    schema = (response_format.get("json_schema") or {}).get("schema") or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    for k in required:
        if k not in parsed:
            return (True, False)
    if schema.get("additionalProperties") is False:
        if any(k not in props for k in parsed):
            return (True, False)
    for k, val in parsed.items():
        spec = props.get(k)
        if not spec:
            continue
        t = spec.get("type")
        if t == "string" and not isinstance(val, str):
            return (True, False)
        if t == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return (True, False)
        if t == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            return (True, False)
        if t == "boolean" and not isinstance(val, bool):
            return (True, False)
    return (True, True)


def chat_stream(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    repeat_penalty: float | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    response_format: dict | None = None,
    reasoning_effort: str | None = None,
    api_key: str | None = None,
    timeout: float = 600.0,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    if repeat_penalty is not None:
        payload["repeat_penalty"] = repeat_penalty
    if seed is not None:
        payload["seed"] = seed
    if stop is not None:
        payload["stop"] = stop
    if response_format is not None:
        payload["response_format"] = response_format
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    first_token_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_tokens = 0
    finish_reason = None
    usage: dict = {}
    timings: dict = {}
    ignored_header = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            ignored_header = resp.headers.get("X-Slipstone-Ignored")
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if "usage" in obj and obj["usage"]:
                    usage = obj["usage"]
                if "timings" in obj and obj["timings"]:
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    rc = delta.get("reasoning_content") or ""
                    ct = delta.get("content") or ""
                    if rc or ct:
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        chunk_tokens += 1
                        if rc:
                            reasoning_parts.append(rc)
                        if ct:
                            content_parts.append(ct)
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        return {
            "status": err.code,
            "error": err_body,
            "content": "",
            "reasoning": "",
            "finish_reason": None,
            "ignored_header": err.headers.get("X-Slipstone-Ignored") if err.headers else None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "decode_tps": 0.0,
            "wall_tps": 0.0,
            "prefill_tps": 0.0,
            "server_decode_tps": None,
            "server_prefill_tps": None,
        }

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = (first_token_t - t0) * 1000.0 if first_token_t is not None else total_ms
    decode_s = max(1e-6, t_end - (first_token_t if first_token_t is not None else t0))

    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    completion_tokens = int(
        usage.get("completion_tokens") or timings.get("predicted_n") or chunk_tokens
    )
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or timings.get("cache_n")
        or 0
    )

    # Identical client wall clock across every server.
    # If hidden/suppressed thinking tokens occurred before the first visible SSE chunk,
    # or if tokens arrived in a single/burst flush (<= 2 chunks or < 5 ms decode span),
    # fall back to conservative end-to-end tok/s so decode_tps is never inflated.
    burst_or_suppressed = (
        chunk_tokens <= 2
        or decode_s < 0.005
        or (chunk_tokens > 0 and completion_tokens >= 8 and chunk_tokens < completion_tokens * 0.5)
    )
    wall_tps = completion_tokens / max(1e-6, total_ms / 1000.0) if completion_tokens > 0 else 0.0
    if burst_or_suppressed:
        decode_tps = wall_tps
    else:
        decode_tps = max(0, completion_tokens - 1) / decode_s if completion_tokens > 1 else 0.0

    new_prompt_tokens = max(0, prompt_tokens - cached_tokens)
    prefill_tps = new_prompt_tokens / (ttft_ms / 1000.0) if (new_prompt_tokens > 0 and ttft_ms > 0) else 0.0

    server_decode_tps = round(float(timings["predicted_per_second"]), 2) if timings.get("predicted_per_second") else None
    server_prefill_tps = round(float(timings["prompt_per_second"]), 2) if (timings.get("prompt_per_second") and new_prompt_tokens > 0) else None

    content_text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)
    output_sha256 = hashlib.sha256(
        (reasoning_text + "\x00" + content_text).encode("utf-8")
    ).hexdigest()
    return {
        "status": status,
        "content": content_text,
        "reasoning": reasoning_text,
        "output_sha256": output_sha256,
        "answer_chars": len(content_text.strip()),
        "reasoning_chars": len(reasoning_text.strip()),
        "finish_reason": finish_reason,
        "ignored_header": ignored_header,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "chunk_tokens": chunk_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "decode_reliable": (completion_tokens >= 16 and not burst_or_suppressed),
        "wall_tps": round(wall_tps, 2),
        "prefill_tps": round(prefill_tps, 2),
        "server_decode_tps": server_decode_tps,
        "server_prefill_tps": server_prefill_tps,
    }


def run_suite(args: argparse.Namespace) -> dict:
    spec = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    vram_mon = VramMonitor(interval_s=0.5)
    vram_mon.start()

    results: dict = {
        "suite": spec["suite"],
        "label": args.label,
        "clock": "client_wall",
        "ttft_definition": "request_start_to_first_content_or_reasoning_delta",
        "base_url": "http://127.0.0.1" if args.sanitize else args.base_url,
        "model": args.model,
        "mode": args.mode,
        "reasoning_effort": args.reasoning_effort,
        "hardware_before": query_hardware_snapshot(sanitize=args.sanitize),
        "prompts": [],
        "needles": [],
        "prefix_cache": None,
        "sampling_checks": None,
        "queue_check": None,
    }

    try:
        # Optional warmup request (excluded from summary metrics)
        if not args.no_warmup:
            _ = chat_stream(
                args.base_url,
                args.model,
                [{"role": "user", "content": "Say ok."}],
                max_tokens=16,
                temperature=0.0,
                reasoning_effort=args.reasoning_effort,
                api_key=args.api_key,
            )

        # 1. Public prompt suite
        for item in spec["prompts"]:
            t_param = 0.0 if args.mode == "greedy" else args.temperature
            top_p = None if args.mode == "greedy" else args.top_p
            top_k = None if args.mode == "greedy" else args.top_k
            min_p = None if args.mode == "greedy" else args.min_p
            seed = None if args.mode == "greedy" else args.seed

            r = chat_stream(
                args.base_url,
                args.model,
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=item["max_tokens"],
                temperature=t_param,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                stop=item.get("stop"),
                response_format=item.get("response_format"),
                reasoning_effort=args.reasoning_effort,
                api_key=args.api_key,
            )
            checks: dict = {"answer_non_empty": r["answer_chars"] > 0}
            if item.get("response_format"):
                obj_ok, schema_ok = validate_json_schema(r["content"], item["response_format"])
                checks["json_object_parsed"] = obj_ok
                checks["json_schema_valid"] = schema_ok
            if item.get("stop"):
                checks["stop_not_leaked"] = all(s not in r["content"] for s in item["stop"])
                checks["finish_is_stop"] = r["finish_reason"] == "stop"
            r["id"] = item["id"]
            r["category"] = item["category"]
            r["checks"] = checks
            if args.sanitize:
                # Keep reports compact and clean for version control while retaining checks & metrics.
                r.pop("content", None)
                r.pop("reasoning", None)
            results["prompts"].append(r)
            print(
                f"[{args.label}] {item['id']:24s} | {r['completion_tokens']:4d} tok | "
                f"TTFT {r['ttft_ms']:7.1f} ms | {r['decode_tps']:7.2f} tok/s (client) | "
                f"finish={r['finish_reason']} | checks={checks}",
                flush=True,
            )

        decode_vals = [p["decode_tps"] for p in results["prompts"] if p["completion_tokens"] >= 16]
        wall_vals = [p["wall_tps"] for p in results["prompts"] if p["completion_tokens"] >= 16]
        ttft_vals = [p["ttft_ms"] for p in results["prompts"]]
        total_completion_tokens = sum(p["completion_tokens"] for p in results["prompts"])
        total_wall_s = sum(p["total_ms"] for p in results["prompts"]) / 1000.0
        results["prompt_summary"] = {
            "count": len(results["prompts"]),
            "prompts_with_visible_answer": sum(1 for p in results["prompts"] if p["answer_chars"] > 0),
            "total_completion_tokens": total_completion_tokens,
            "median_decode_tps": round(statistics.median(decode_vals), 2) if decode_vals else 0.0,
            "mean_decode_tps": round(statistics.mean(decode_vals), 2) if decode_vals else 0.0,
            "min_decode_tps": round(min(decode_vals), 2) if decode_vals else 0.0,
            "max_decode_tps": round(max(decode_vals), 2) if decode_vals else 0.0,
            "median_wall_tps": round(statistics.median(wall_vals), 2) if wall_vals else 0.0,
            "aggregate_wall_tps": round(total_completion_tokens / max(1e-6, total_wall_s), 2),
            "median_ttft_ms": round(statistics.median(ttft_vals), 2) if ttft_vals else 0.0,
            "total_wall_s": round(total_wall_s, 2),
        }

        # 2. Multi-depth NIAH (4K, 16K, 64K)
        code = spec["needle_code"]
        for depth in args.needle_depths:
            prompt = build_needle_prompt(depth, code)
            r = chat_stream(
                args.base_url,
                args.model,
                [{"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0.0,
                reasoning_effort=args.reasoning_effort,
                api_key=args.api_key,
            )
            found = code in r["content"]
            needle_decode = r["decode_tps"] if r.get("decode_reliable") else None
            entry = {
                "target_tokens": depth,
                "prompt_tokens": r["prompt_tokens"],
                "ttft_ms": r["ttft_ms"],
                "prefill_tps": r["prefill_tps"],
                "decode_tps": needle_decode,
                "server_prefill_tps": r["server_prefill_tps"],
                "server_decode_tps": r["server_decode_tps"],
                "completion_tokens": r["completion_tokens"],
                "needle_found": found,
            }
            results["needles"].append(entry)
            dec_str = f"{needle_decode:6.2f} tok/s" if needle_decode is not None else "n/a (short)"
            print(
                f"[{args.label}] needle@{depth:<6d} ({r['prompt_tokens']} tok) | "
                f"prefill {r['prefill_tps']:8.1f} tok/s | TTFT {r['ttft_ms']:7.1f} ms | "
                f"decode {dec_str} | found={found}",
                flush=True,
            )

        # 3. Coding-agent system-prompt KV prefix cache reuse (independent user turns)
        if not args.skip_prefix_cache:
            sys_prompt = build_agent_system_prompt(args.prefix_tokens)
            cold = chat_stream(
                args.base_url,
                args.model,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "What is 19 * 23? Answer briefly."},
                ],
                max_tokens=64,
                temperature=0.0,
                reasoning_effort=args.reasoning_effort,
                api_key=args.api_key,
            )
            warm = chat_stream(
                args.base_url,
                args.model,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Name three prime numbers between 50 and 70."},
                ],
                max_tokens=64,
                temperature=0.0,
                reasoning_effort=args.reasoning_effort,
                api_key=args.api_key,
            )
            speedup = round(cold["ttft_ms"] / max(1e-3, warm["ttft_ms"]), 2)
            results["prefix_cache"] = {
                "cold_prompt_tokens": cold["prompt_tokens"],
                "cold_ttft_ms": cold["ttft_ms"],
                "warm_prompt_tokens": warm["prompt_tokens"],
                "warm_cached_tokens": warm["cached_tokens"],
                "warm_ttft_ms": warm["ttft_ms"],
                "ttft_speedup": speedup,
            }
            print(
                f"[{args.label}] prefix_cache | cold {cold['ttft_ms']:.1f} ms ({cold['prompt_tokens']} tok) -> "
                f"warm {warm['ttft_ms']:.1f} ms ({warm['cached_tokens']} cached) | {speedup:.2f}x TTFT speedup",
                flush=True,
            )

        # 4. Sampling determinism + concurrent FIFO queue check
        if not args.skip_feature_checks:
            s_prompt = [{"role": "user", "content": "Invent 5 creative names for a rust systems crate."}]
            s1 = chat_stream(
                args.base_url, args.model, s_prompt, max_tokens=64,
                temperature=0.9, top_p=0.95, top_k=40, min_p=0.05, seed=42,
                reasoning_effort=args.reasoning_effort, api_key=args.api_key,
            )
            s2 = chat_stream(
                args.base_url, args.model, s_prompt, max_tokens=64,
                temperature=0.9, top_p=0.95, top_k=40, min_p=0.05, seed=42,
                reasoning_effort=args.reasoning_effort, api_key=args.api_key,
            )
            s3 = chat_stream(
                args.base_url, args.model, s_prompt, max_tokens=64,
                temperature=0.9, top_p=0.95, top_k=40, min_p=0.05, seed=99,
                reasoning_effort=args.reasoning_effort, api_key=args.api_key,
            )
            results["sampling_checks"] = {
                "seed42_deterministic": (s1["content"] == s2["content"] and s1["reasoning"] == s2["reasoning"]),
                "seed42_vs_seed99_differs": (s1["content"] != s3["content"] or s1["reasoning"] != s3["reasoning"]),
                "ignored_header_absent": s1["ignored_header"] is None,
            }

            def fire_one(idx: int) -> dict:
                return chat_stream(
                    args.base_url,
                    args.model,
                    [{"role": "user", "content": f"Reply with just the integer {100 + idx}."}],
                    max_tokens=32,
                    temperature=0.0,
                    reasoning_effort=args.reasoning_effort,
                    api_key=args.api_key,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                futs = [pool.submit(fire_one, i) for i in range(3)]
                outs = [f.result() for f in futs]
            results["queue_check"] = {
                "concurrent_requests": 3,
                "all_200": all(o["status"] == 200 for o in outs),
                "statuses": [o["status"] for o in outs],
            }
            print(
                f"[{args.label}] checks | sampling={results['sampling_checks']} | queue={results['queue_check']}",
                flush=True,
            )
    finally:
        vram_obs = vram_mon.stop()
        if vram_obs is not None:
            results["vram_observed"] = vram_obs
        results["hardware_after"] = query_hardware_snapshot(sanitize=args.sanitize)

    return results


def all_checks_passed(res: dict) -> bool:
    for p in res.get("prompts", []):
        if p.get("status") != 200:
            return False
        c = p.get("checks") or {}
        if "json_schema_valid" in c and not c["json_schema_valid"]:
            return False
        if "stop_not_leaked" in c and not c["stop_not_leaked"]:
            return False
    for n in res.get("needles", []):
        if not n.get("needle_found"):
            return False
    qc = res.get("queue_check")
    if qc is not None and not qc.get("all_200"):
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Slipstone reproducible public benchmark runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("public_prompts.json")))
    ap.add_argument("--mode", choices=["greedy", "sampled"], default="sampled")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--needle-depths", type=int, nargs="*", default=[4096, 16384, 65536])
    ap.add_argument("--prefix-tokens", type=int, default=4096)
    ap.add_argument("--skip-prefix-cache", action="store_true")
    ap.add_argument("--skip-feature-checks", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--sanitize", action="store_true", help="Omit host details and full completion text for repo-checked reports")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any needle, schema, stop, or queue check fails")
    ap.add_argument("--api-key", default=os.environ.get("SLIPSTONE_API_KEY"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = run_suite(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {args.out}")
    if args.strict and not all_checks_passed(res):
        print("STRICT CHECK FAILED: one or more checks did not pass", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
