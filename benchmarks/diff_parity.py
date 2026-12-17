#!/usr/bin/env python3
"""Zero-dependency differential parity harness for Slipstone vs vLLM / llama-server.

Compares per-token OpenAI `/v1/chat/completions` `logprobs` and `top_logprobs`,
exact token identity, argmax margins, symmetric KL / Jensen-Shannon divergence,
probability cosine similarity, JSON-schema validity, and prefix-cache hit parity.

Examples:
  # Cross-engine differential parity (e.g., vLLM or llama-server vs Slipstone)
  python3 benchmarks/diff_parity.py compare \
      --ref-url http://127.0.0.1:8000 --ref-model bonsai-2.5-27b \
      --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
      --top-logprobs 10 --max-tokens 64

  # Cross-engine differential parity on a single GPU (two-pass record + compare)
  python3 benchmarks/diff_parity.py record \
      --ref-url http://127.0.0.1:8000 --ref-model bonsai-2.5-27b \
      --top-logprobs 10 --max-tokens 64 --out /tmp/ref.json
  python3 benchmarks/diff_parity.py compare \
      --ref-file /tmp/ref.json \
      --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
      --top-logprobs 10 --max-tokens 64

  # Single-endpoint cold vs warm prefix-cache parity check
  python3 benchmarks/diff_parity.py prefix \
      --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
      --top-logprobs 10 --max-tokens 64

  # Offline self-test (in-process mock OpenAI servers; no GPU needed)
  python3 benchmarks/diff_parity.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import re
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "deterministic_arithmetic",
        "messages": [
            {"role": "system", "content": "Answer concisely with no filler."},
            {"role": "user", "content": "Compute 137 * 29 step by step and state the final integer."},
        ],
    },
    {
        "id": "long_prefix_recall",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise systems engineer. Reference table:\n"
                    + "\n".join(
                        f"entry_{i:03d}: code=K{(i * 73 + 19) % 997:03d}, sector={(i % 7) + 1}"
                        for i in range(64)
                    )
                ),
            },
            {
                "role": "user",
                "content": "What are the code and sector for entry_042 and entry_059?",
            },
        ],
    },
    {
        "id": "json_schema_strict",
        "messages": [
            {"role": "system", "content": "Return only valid JSON matching the schema."},
            {"role": "user", "content": "Summarize Rust's ownership rules in one object."},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "summary",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "topic": {"type": "string"},
                        "rule_count": {"type": "integer"},
                    },
                    "required": ["topic", "rule_count"],
                },
            },
        },
    },
]


def post_chat(
    base_url: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            parsed = json.loads(raw)
            parsed["_elapsed_ms"] = elapsed_ms
            return parsed
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def extract_token_records(resp: dict[str, Any]) -> tuple[str, list[dict[str, Any]], int]:
    choices = resp.get("choices") or []
    if not choices:
        return "", [], 0
    ch = choices[0]
    content = (ch.get("message") or {}).get("content") or ""
    lp_obj = ch.get("logprobs") or {}
    records = lp_obj.get("content") or []
    usage = resp.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    return content, records, cached


def token_key(entry: dict[str, Any]) -> tuple[int, ...]:
    """Canonical token identity using exact byte array when present (preventing
    distinct raw-byte tokens that display as U+FFFD from aliasing)."""
    raw_bytes = entry.get("bytes")
    if isinstance(raw_bytes, list) and all(isinstance(b, int) and 0 <= b <= 255 for b in raw_bytes):
        return tuple(raw_bytes)
    return tuple(str(entry.get("token", "")).encode("utf-8", errors="surrogatepass"))


def finite_logprob(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {val}")


def _parse_finite_float(val: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"non-finite JSON float: {val}")
    return f


def top_logprob_of(entry: dict[str, Any], key: tuple[int, ...]) -> float | None:
    """Return the finite logprob for `key` inside `entry['top_logprobs']`, if present."""
    tops = entry.get("top_logprobs")
    if not isinstance(tops, list):
        return None
    for item in tops:
        if isinstance(item, dict) and token_key(item) == key:
            return finite_logprob(item.get("logprob"))
    return None


def top1_token_key(entry: dict[str, Any]) -> tuple[int, ...] | None:
    """Return the token key with the highest finite logprob in `top_logprobs`."""
    tops = entry.get("top_logprobs")
    if not isinstance(tops, list) or not tops:
        return None
    best_key: tuple[int, ...] | None = None
    best_lp = -math.inf
    for item in tops:
        if not isinstance(item, dict):
            return None
        lp = finite_logprob(item.get("logprob"))
        if lp is None:
            return None
        if best_key is None or lp > best_lp:
            best_lp = lp
            best_key = token_key(item)
    return best_key


def logprob_records_exact_equal(
    ref_resp: dict[str, Any],
    cand_resp: dict[str, Any],
    *,
    require_top_logprobs: bool,
) -> bool:
    """Exact unrounded comparison of chosen token IDs, chosen logprobs, and
    ordered `top_logprobs` records across two responses."""
    _, ref_recs, _ = extract_token_records(ref_resp)
    _, cand_recs, _ = extract_token_records(cand_resp)
    if not ref_recs or len(ref_recs) != len(cand_recs):
        return False
    for r, c in zip(ref_recs, cand_recs):
        if not isinstance(r, dict) or not isinstance(c, dict):
            return False
        if token_key(r) != token_key(c):
            return False
        r_lp = finite_logprob(r.get("logprob"))
        c_lp = finite_logprob(c.get("logprob"))
        if r_lp is None or c_lp is None or r_lp != c_lp:
            return False
        r_tops = r.get("top_logprobs")
        c_tops = c.get("top_logprobs")
        if require_top_logprobs:
            if not isinstance(r_tops, list) or not isinstance(c_tops, list) or not r_tops:
                return False
        else:
            r_tops = r_tops or []
            c_tops = c_tops or []
            if not isinstance(r_tops, list) or not isinstance(c_tops, list):
                return False
        if len(r_tops) != len(c_tops):
            return False
        for rt, ct in zip(r_tops, c_tops):
            if not isinstance(rt, dict) or not isinstance(ct, dict):
                return False
            if token_key(rt) != token_key(ct):
                return False
            rt_lp = finite_logprob(rt.get("logprob"))
            ct_lp = finite_logprob(ct.get("logprob"))
            if rt_lp is None or ct_lp is None or rt_lp != ct_lp:
                return False
    return True


def top_distribution(
    entry: dict[str, Any], require_top_logprobs: bool = False
) -> dict[tuple[int, ...], float] | None:
    tops = entry.get("top_logprobs")
    if require_top_logprobs:
        if not isinstance(tops, list) or len(tops) == 0:
            return None
    elif not tops:
        lp = finite_logprob(entry.get("logprob"))
        if lp is None or ("bytes" not in entry and "token" not in entry):
            return None
        return {token_key(entry): math.exp(min(0.0, lp))}
    if not isinstance(tops, list):
        return None
    dist: dict[tuple[int, ...], float] = {}
    for item in tops:
        if not isinstance(item, dict):
            return None
        lp = finite_logprob(item.get("logprob"))
        if lp is None:
            return None
        dist[token_key(item)] = math.exp(min(0.0, lp))
    return dist if dist else None


def compare_distributions(
    ref_dist: dict[tuple[int, ...], float],
    cand_dist: dict[tuple[int, ...], float],
    eps: float = 1e-12,
) -> tuple[float, float, float]:
    keys = sorted(set(ref_dist.keys()) | set(cand_dist.keys()))
    if not keys:
        return float("inf"), float("inf"), 0.0
    p_raw = [max(ref_dist.get(k, 0.0), eps) for k in keys]
    q_raw = [max(cand_dist.get(k, 0.0), eps) for k in keys]
    ps = sum(p_raw)
    qs = sum(q_raw)
    p = [x / ps for x in p_raw]
    q = [x / qs for x in q_raw]
    sym_kl = 0.0
    js = 0.0
    dot = 0.0
    np2 = 0.0
    nq2 = 0.0
    for pi, qi in zip(p, q):
        mi = 0.5 * (pi + qi)
        sym_kl += 0.5 * (pi * math.log(pi / qi) + qi * math.log(qi / pi))
        js += 0.5 * (pi * math.log(pi / mi) + qi * math.log(qi / mi))
        dot += pi * qi
        np2 += pi * pi
        nq2 += qi * qi
    cos = dot / (math.sqrt(np2) * math.sqrt(nq2)) if np2 > 0.0 and nq2 > 0.0 else 0.0
    cos = max(-1.0, min(1.0, cos))
    return max(0.0, sym_kl), max(0.0, js), cos


SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "uniqueItems",
        "anyOf",
        "oneOf",
        "allOf",
        "title",
        "description",
        "default",
        "$schema",
    }
)


def validate_schema_structure(schema: Any) -> bool:
    """Recursively verify that every schema node (including unevaluated `anyOf`
    branches and optional `properties`) uses only supported keywords."""
    if not isinstance(schema, dict):
        return False
    if set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS:
        return False
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict) or not all(
            validate_schema_structure(sub) for sub in props.values()
        ):
            return False
    if "additionalProperties" in schema:
        ap = schema["additionalProperties"]
        if not isinstance(ap, bool) and not validate_schema_structure(ap):
            return False
    if "items" in schema and not validate_schema_structure(schema["items"]):
        return False
    for comb in ("anyOf", "oneOf", "allOf"):
        if comb in schema:
            subs = schema[comb]
            if not isinstance(subs, list) or not subs or not all(
                validate_schema_structure(sub) for sub in subs
            ):
                return False
    return True


def validate_json_schema(value: Any, schema: dict[str, Any]) -> bool:
    """Validate a parsed JSON value against a strict JSON Schema validator.
    Fails closed (returns False) on any unsupported schema keyword anywhere in
    the schema tree, and applies type-specific constraints even when `type` is
    omitted."""
    if not validate_schema_structure(schema):
        return False
    if "const" in schema and (
        type(value) is not type(schema["const"]) or value != schema["const"]
    ):
        return False
    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not any(
            type(value) is type(opt) and value == opt for opt in schema["enum"]
        ):
            return False
    if "anyOf" in schema:
        if not any(validate_json_schema(value, s) for s in schema["anyOf"]):
            return False
    if "oneOf" in schema:
        if sum(1 for s in schema["oneOf"] if validate_json_schema(value, s)) != 1:
            return False
    if "allOf" in schema:
        if not all(validate_json_schema(value, s) for s in schema["allOf"]):
            return False

    want_type = schema.get("type")
    if want_type == "object":
        if not isinstance(value, dict):
            return False
    elif want_type == "array":
        if not isinstance(value, list):
            return False
    elif want_type == "string":
        if not isinstance(value, str):
            return False
    elif want_type == "integer":
        if not (isinstance(value, int) and not isinstance(value, bool)):
            return False
    elif want_type == "number":
        if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
    elif want_type == "boolean":
        if not isinstance(value, bool):
            return False
    elif want_type == "null":
        if value is not None:
            return False
    elif want_type is not None:
        return False

    if isinstance(value, dict):
        for req_k in schema.get("required") or []:
            if req_k not in value:
                return False
        props = schema.get("properties") or {}
        ap = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                if not validate_json_schema(v, props[k]):
                    return False
            elif ap is False:
                return False
            elif isinstance(ap, dict) and not validate_json_schema(v, ap):
                return False
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return False
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return False
        if schema.get("uniqueItems") is True:
            seen_items = [json.dumps(el, sort_keys=True) for el in value]
            if len(seen_items) != len(set(seen_items)):
                return False
        if "items" in schema and not all(
            validate_json_schema(el, schema["items"]) for el in value
        ):
            return False
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return False
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return False
        if "pattern" in schema:
            if not isinstance(schema["pattern"], str) or re.search(schema["pattern"], value) is None:
                return False
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return False
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            return False
    return True


def argmax_margin(entry: dict[str, Any]) -> float | None:
    tops = entry.get("top_logprobs") or []
    vals = sorted(
        (float(t["logprob"]) for t in tops if math.isfinite(float(t.get("logprob", math.nan)))),
        reverse=True,
    )
    if len(vals) >= 2:
        return vals[0] - vals[1]
    return None


def compare_responses(
    prompt_id: str,
    ref_resp: dict[str, Any],
    cand_resp: dict[str, Any],
    expect_json: bool = False,
    json_schema: dict[str, Any] | None = None,
    require_warm_cache: bool = False,
    require_top_logprobs: bool = True,
) -> dict[str, Any]:
    ref_text, ref_recs, ref_cached = extract_token_records(ref_resp)
    cand_text, cand_recs, cand_cached = extract_token_records(cand_resp)
    n_ref = len(ref_recs)
    n_cand = len(cand_recs)
    n_cmp = min(n_ref, n_cand)
    matches = 0
    first_div: int | None = None
    first_div_diag: dict[str, Any] | None = None
    max_abs_lp = 0.0
    kl_vals: list[float] = []
    js_vals: list[float] = []
    cos_vals: list[float] = []
    margins: list[float] = []
    score_errors = 0

    # Score positions up to and including the first divergence (where both models
    # still share identical prefix history); stop after divergence to avoid
    # scoring misaligned suffixes.
    for i in range(n_cmp):
        r = ref_recs[i]
        c = cand_recs[i]
        r_key = token_key(r)
        c_key = token_key(c)
        r_lp = finite_logprob(r.get("logprob"))
        c_lp = finite_logprob(c.get("logprob"))
        if r_lp is not None and c_lp is not None:
            max_abs_lp = max(max_abs_lp, abs(r_lp - c_lp))
        else:
            max_abs_lp = float("inf")
            score_errors += 1
        r_dist = top_distribution(r, require_top_logprobs=require_top_logprobs)
        c_dist = top_distribution(c, require_top_logprobs=require_top_logprobs)
        if r_dist is None or c_dist is None:
            score_errors += 1
            kl_vals.append(float("inf"))
            js_vals.append(float("inf"))
            cos_vals.append(0.0)
        else:
            skl, js, cos = compare_distributions(r_dist, c_dist)
            kl_vals.append(skl)
            js_vals.append(js)
            cos_vals.append(cos)
        m = argmax_margin(r)
        if m is not None:
            margins.append(m)
        if r_key == c_key:
            matches += 1
        else:
            first_div = i
            cm = argmax_margin(c)
            div_skl = kl_vals[-1] if kl_vals else float("inf")
            div_cos = cos_vals[-1] if cos_vals else 0.0
            r_top1 = top1_token_key(r)
            c_top1 = top1_token_key(c)
            r_lp_r = top_logprob_of(r, r_top1) if r_top1 is not None else None
            r_lp_c = top_logprob_of(r, c_top1) if c_top1 is not None else None
            c_lp_c = top_logprob_of(c, c_top1) if c_top1 is not None else None
            c_lp_r = top_logprob_of(c, r_top1) if r_top1 is not None else None
            strict_inversion = (
                r_lp_r is not None
                and r_lp_c is not None
                and c_lp_c is not None
                and c_lp_r is not None
                and r_lp_r > r_lp_c
                and c_lp_c > c_lp_r
            )
            near_tie = (
                r_top1 is not None
                and c_top1 is not None
                and r_top1 != c_top1
                and r_key == r_top1
                and c_key == c_top1
                and strict_inversion
                and (m is not None and m < 0.05)
                and (cm is not None and cm < 0.05)
                and math.isfinite(div_skl)
                and div_cos >= 0.99
            )
            first_div_diag = {
                "step": i,
                "ref_token": str(r.get("token", "")),
                "cand_token": str(c.get("token", "")),
                "ref_top1_margin": round(m, 6) if m is not None else None,
                "cand_top1_margin": round(cm, 6) if cm is not None else None,
                "sym_kl_nats": round(div_skl, 6) if math.isfinite(div_skl) else None,
                "prob_cosine": round(div_cos, 6),
                "near_tie_flip": near_tie,
            }
            break

    if first_div is None and n_ref != n_cand:
        first_div = n_cmp

    denom = max(n_ref, n_cand)
    has_scored_tokens = (
        n_ref > 0
        and n_cand > 0
        and len(kl_vals) > 0
        and score_errors == 0
        and math.isfinite(max_abs_lp)
    )
    exact_rate = (matches / denom) if denom > 0 else 0.0
    json_valid: bool | None = None
    if expect_json or json_schema is not None:
        try:
            parsed_json = json.loads(
                cand_text,
                parse_constant=_reject_json_constant,
                parse_float=_parse_finite_float,
            )
            json_valid = (
                validate_json_schema(parsed_json, json_schema)
                if isinstance(json_schema, dict)
                else True
            )
        except (json.JSONDecodeError, ValueError, OverflowError):
            json_valid = False

    warm_cache_hit = (not require_warm_cache) or (cand_cached > 0)

    return {
        "id": prompt_id,
        "ref_tokens": n_ref,
        "cand_tokens": n_cand,
        "scored_positions": len(kl_vals),
        "prefix_aligned_steps": len(kl_vals),
        "has_scored_tokens": has_scored_tokens,
        "exact_token_match_rate": round(exact_rate, 6),
        "first_divergence_pos": first_div,
        "first_divergence_diagnostics": first_div_diag,
        "max_abs_chosen_logprob_diff": round(max_abs_lp, 6) if math.isfinite(max_abs_lp) else None,
        "mean_sym_kl_nats": (
            round(sum(kl_vals) / len(kl_vals), 6)
            if (kl_vals and all(math.isfinite(x) for x in kl_vals))
            else None
        ),
        "max_js_divergence_nats": (
            round(max(js_vals), 6) if (js_vals and all(math.isfinite(x) for x in js_vals)) else None
        ),
        "min_prob_cosine": round(min(cos_vals), 6) if cos_vals else 0.0,
        "mean_ref_argmax_margin": round(sum(margins) / len(margins), 6) if margins else None,
        "ref_cached_tokens": ref_cached,
        "cand_cached_tokens": cand_cached,
        "warm_cache_hit": warm_cache_hit,
        "text_identical": bool(ref_text) and ref_text == cand_text,
        "json_valid": json_valid,
    }


def parse_sweep_lengths(spec: str | None) -> list[int]:
    """Parse and fail-closed validate `--sweep-lengths` (e.g. `256,1024,4096`)."""
    if spec is None or not spec.strip():
        return []
    lengths: list[int] = []
    seen: set[int] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok or not (tok.isascii() and tok.isdigit()):
            raise ValueError(f"invalid sweep length {raw!r}: expected positive integer")
        n = int(tok)
        if n < 64 or n > 262_144:
            raise ValueError(f"sweep length {n} outside supported range 64..=262144")
        if n in seen:
            raise ValueError(f"duplicate sweep length {n}")
        seen.add(n)
        lengths.append(n)
    return lengths


def build_sweep_prompts(lengths: list[int]) -> list[dict[str, Any]]:
    """Build deterministic multi-length long-context recall prompts (~N tokens each)
    with strictly distinct horizons for every target length in 64..=262144."""
    prompts: list[dict[str, Any]] = []
    for target_tokens in lengths:
        # Base overhead is ~28 tokens; each entry line is ~8 tokens; remainder
        # uses deterministic 1-token filler words so every distinct horizon
        # (including 64 vs 100) produces a distinct prompt length and payload.
        budget = max(8, target_tokens - 28)
        n_rows = max(2, budget // 8)
        rem_words = budget - n_rows * 8
        probe_idx = n_rows // 2
        lines = [
            f"e{i:04d}=K{(i * 73 + 19) % 997:03d}:S{(i % 7) + 1}"
            for i in range(n_rows)
        ]
        tail = " ".join(f"w{k}" for k in range(rem_words)) if rem_words > 0 else ""
        sys_content = (
            f"You are a precise systems engineer (horizon={target_tokens}). "
            "Reference table:\n"
            + "\n".join(lines)
            + (f"\n{tail}" if tail else "")
        )
        prompts.append(
            {
                "id": f"sweep_len_{target_tokens}",
                "target_tokens": target_tokens,
                "messages": [
                    {
                        "role": "system",
                        "content": sys_content,
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Report the exact code and sector for e{probe_idx:04d} "
                            "and e0000 in one concise sentence."
                        ),
                    },
                ],
            }
        )
    return prompts


def load_prompts(path: str | None, sweep_lengths: list[int] | None = None) -> list[dict[str, Any]]:
    if sweep_lengths:
        if path:
            raise ValueError("pass either --prompts-file OR --sweep-lengths, not both")
        return build_sweep_prompts(sweep_lengths)
    if not path:
        return DEFAULT_PROMPTS
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("prompts file must be a JSON array")
    return data


def build_payload(
    model: str,
    item: dict[str, Any],
    max_tokens: int,
    top_logprobs: int,
    temperature: float,
    seed: int,
    reasoning_effort: str | None = "none",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": item["messages"],
        "stream": False,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if "response_format" in item:
        payload["response_format"] = item["response_format"]
    return payload


def extract_schema(item: dict[str, Any]) -> dict[str, Any] | None:
    rf = item.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return js["schema"]
    return None


def evaluate_suite(
    results: list[dict[str, Any]],
    max_kl: float,
    min_cosine: float,
    min_token_match: float,
    max_chosen_diff: float = 0.25,
) -> tuple[bool, dict[str, Any]]:
    if not results:
        return False, {
            "passed": False,
            "error": "empty prompt suite",
            "prompts": 0,
            "results": [],
        }
    missing_scores = any(not r.get("has_scored_tokens", False) for r in results)
    kl_list = [
        r["mean_sym_kl_nats"] for r in results if isinstance(r.get("mean_sym_kl_nats"), (int, float))
    ]
    diff_list = [
        r["max_abs_chosen_logprob_diff"]
        for r in results
        if isinstance(r.get("max_abs_chosen_logprob_diff"), (int, float))
    ]
    worst_kl = max(kl_list) if len(kl_list) == len(results) else float("inf")
    worst_chosen_diff = max(diff_list) if len(diff_list) == len(results) else float("inf")
    worst_cos = min(r["min_prob_cosine"] for r in results)
    worst_match = min(r["exact_token_match_rate"] for r in results)
    bad_json = any(r["json_valid"] is False for r in results)
    bad_cache = any(r.get("warm_cache_hit") is False for r in results)
    passed = (
        not missing_scores
        and math.isfinite(worst_kl)
        and worst_kl <= max_kl
        and math.isfinite(worst_chosen_diff)
        and worst_chosen_diff <= max_chosen_diff
        and worst_cos >= min_cosine
        and worst_match >= min_token_match
        and not bad_json
        and not bad_cache
    )
    summary = {
        "passed": passed,
        "prompts": len(results),
        "missing_scores": missing_scores,
        "bad_json": bad_json,
        "bad_cache": bad_cache,
        "worst_mean_sym_kl_nats": worst_kl if math.isfinite(worst_kl) else None,
        "worst_max_abs_chosen_logprob_diff": (
            worst_chosen_diff if math.isfinite(worst_chosen_diff) else None
        ),
        "worst_min_prob_cosine": worst_cos,
        "worst_exact_token_match_rate": worst_match,
        "thresholds": {
            "max_kl": max_kl,
            "max_chosen_diff": max_chosen_diff,
            "min_cosine": min_cosine,
            "min_token_match": min_token_match,
        },
        "results": results,
    }
    return passed, summary


def run_self_test() -> int:
    """Verify differential parity logic against in-process loopback mock servers."""

    def make_handler(drift: float) -> type[http.server.BaseHTTPRequestHandler]:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                want_json = isinstance(req.get("response_format"), dict)
                scope = self.headers.get("X-Slipstone-Scope", "")
                cached = 64 if scope.endswith("warm") else 0
                if want_json:
                    text = '{"topic":"ownership","rule_count":3}'
                    toks = [
                        (text, -0.05 + drift, [(text, -0.05 + drift), ("{}", -3.0 - drift)]),
                    ]
                else:
                    toks = [
                        ("3973", -0.02, [("3973", -0.02), ("3972", -4.0)])
                        if drift == 0.0
                        else ("3972", -0.40, [("3972", -0.40), ("3973", -1.10)]),
                    ]
                lp_content = [
                    {
                        "token": t,
                        "logprob": lp,
                        "bytes": list(t.encode("utf-8")),
                        "top_logprobs": [
                            {"token": alt, "logprob": alp, "bytes": list(alt.encode("utf-8"))}
                            for alt, alp in alts
                        ],
                    }
                    for t, lp, alts in toks
                ]
                resp = {
                    "id": "chatcmpl_mock",
                    "object": "chat.completion",
                    "created": 0,
                    "model": req.get("model", "mock"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": toks[0][0]},
                            "logprobs": {"content": lp_content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 96,
                        "completion_tokens": len(toks),
                        "total_tokens": 96 + len(toks),
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        return Handler

    servers: list[socketserver.TCPServer] = []
    urls: list[str] = []
    for drift in (0.0, 0.0, 0.5):
        srv = socketserver.TCPServer(("127.0.0.1", 0), make_handler(drift))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        servers.append(srv)
        host, port = srv.server_address
        urls.append(f"http://{host}:{port}")

    try:
        prompts = DEFAULT_PROMPTS
        # 1. Identical servers must PASS with 0 KL, cosine 1.0, 100% token match.
        same_res = []
        for p in prompts:
            pl = build_payload("mock", p, 32, 5, 0.0, 42)
            r1 = post_chat(urls[0], pl)
            r2 = post_chat(urls[1], pl)
            same_res.append(
                compare_responses(
                    p["id"],
                    r1,
                    r2,
                    expect_json="response_format" in p,
                    json_schema=extract_schema(p),
                )
            )
        ok_same, sum_same = evaluate_suite(same_res, max_kl=0.05, min_cosine=0.99, min_token_match=1.0)
        if not ok_same:
            print(f"SELF-TEST FAIL (expected pass): {json.dumps(sum_same)}", file=sys.stderr)
            return 1

        # 2. Drifted server must FAIL detection.
        drift_res = []
        for p in prompts[:1]:
            pl = build_payload("mock", p, 32, 5, 0.0, 42)
            r1 = post_chat(urls[0], pl)
            r3 = post_chat(urls[2], pl)
            drift_res.append(compare_responses(p["id"], r1, r3, False))
        ok_drift, _ = evaluate_suite(drift_res, max_kl=0.05, min_cosine=0.99, min_token_match=1.0)
        if ok_drift:
            print("SELF-TEST FAIL (drifted candidate unexpectedly passed)", file=sys.stderr)
            return 1

        # 3. Negative controls: empty suite, missing logprobs, distinct byte tokens
        #    displaying as U+FFFD, invalid JSON schema ({}), and warm prefix check
        #    with 0 cached tokens must ALL fail.
        neg_empty, _ = evaluate_suite([], 0.05, 0.99, 1.0)
        no_lp = {"choices": [{"message": {"content": "hi"}, "logprobs": None}]}
        neg_no_lp, _ = evaluate_suite([compare_responses("nolp", no_lp, no_lp)], 0.05, 0.99, 1.0)
        fffd_a = {
            "choices": [
                {
                    "message": {"content": "\ufffd"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "\ufffd",
                                "bytes": [0xC3],
                                "logprob": -0.01,
                                "top_logprobs": [{"token": "\ufffd", "bytes": [0xC3], "logprob": -0.01}],
                            }
                        ]
                    },
                }
            ]
        }
        fffd_b = {
            "choices": [
                {
                    "message": {"content": "\ufffd"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "\ufffd",
                                "bytes": [0xE2],
                                "logprob": -0.01,
                                "top_logprobs": [{"token": "\ufffd", "bytes": [0xE2], "logprob": -0.01}],
                            }
                        ]
                    },
                }
            ]
        }
        neg_fffd, _ = evaluate_suite([compare_responses("fffd", fffd_a, fffd_b)], 0.05, 0.99, 1.0)
        bad_schema_resp = {
            "choices": [
                {
                    "message": {"content": "{}"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "{}",
                                "bytes": [123, 125],
                                "logprob": -0.01,
                                "top_logprobs": [{"token": "{}", "bytes": [123, 125], "logprob": -0.01}],
                            }
                        ]
                    },
                }
            ]
        }
        neg_schema, _ = evaluate_suite(
            [
                compare_responses(
                    "schema",
                    bad_schema_resp,
                    bad_schema_resp,
                    expect_json=True,
                    json_schema=extract_schema(DEFAULT_PROMPTS[2]),
                )
            ],
            0.05,
            0.99,
            1.0,
        )
        neg_cache, _ = evaluate_suite(
            [compare_responses("cache0", bad_schema_resp, bad_schema_resp, require_warm_cache=True)],
            0.05,
            0.99,
            1.0,
        )
        # Missing chosen logprob (with valid non-empty top_logprobs) must fail closed independently.
        missing_lp_resp = {
            "choices": [
                {
                    "message": {"content": "hi"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "hi",
                                "bytes": [104, 105],
                                "top_logprobs": [
                                    {"token": "hi", "logprob": -0.01, "bytes": [104, 105]}
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        neg_missing_lp, _ = evaluate_suite(
            [compare_responses("missing_lp", missing_lp_resp, missing_lp_resp, require_top_logprobs=True)],
            0.05,
            0.99,
            1.0,
        )
        missing_alts_resp = {
            "choices": [
                {
                    "message": {"content": "hi"},
                    "logprobs": {
                        "content": [
                            {"token": "hi", "logprob": -0.01, "bytes": [104, 105], "top_logprobs": []}
                        ]
                    },
                }
            ]
        }
        neg_missing_alts, _ = evaluate_suite(
            [compare_responses("missing_alts", missing_alts_resp, missing_alts_resp, require_top_logprobs=True)],
            0.05,
            0.99,
            1.0,
        )
        # Unsupported schema keywords (including nested in unevaluated anyOf / absent optional
        # properties) and implicit-type constraints must all fail closed.
        neg_unknown_kw = validate_json_schema("abc", {"type": "string", "notARealKeyword": 1})
        neg_nested_anyof = validate_json_schema(
            "abc",
            {"anyOf": [{"type": "string"}, {"type": "string", "notARealKeyword": 1}]},
        )
        neg_nested_opt = validate_json_schema(
            {},
            {"type": "object", "properties": {"opt": {"type": "string", "notARealKeyword": 1}}},
        )
        neg_const_fail = validate_json_schema("abc", {"type": "string", "const": "xyz"})
        neg_minlen_fail = validate_json_schema("ab", {"minLength": 3})
        neg_req_notype_fail = validate_json_schema({}, {"required": ["a"]})

        if any(
            [
                neg_empty,
                neg_no_lp,
                neg_fffd,
                neg_schema,
                neg_cache,
                neg_missing_lp,
                neg_missing_alts,
                neg_unknown_kw,
                neg_nested_anyof,
                neg_nested_opt,
                neg_const_fail,
                neg_minlen_fail,
                neg_req_notype_fail,
            ]
        ):
            print(
                f"SELF-TEST FAIL (negative control passed: empty={neg_empty} no_lp={neg_no_lp} "
                f"fffd={neg_fffd} schema={neg_schema} cache0={neg_cache} "
                f"missing_lp={neg_missing_lp} missing_alts={neg_missing_alts} "
                f"unknown_kw={neg_unknown_kw} nested_anyof={neg_nested_anyof} "
                f"nested_opt={neg_nested_opt} const={neg_const_fail} "
                f"minlen={neg_minlen_fail} req_notype={neg_req_notype_fail})",
                file=sys.stderr,
            )
            return 1

        # 4. Two-pass record / --ref-file round-trip check (single-GPU workflow).
        rec_map: dict[str, Any] = {}
        for p in prompts:
            pl = build_payload("mock", p, 32, 5, 0.0, 42)
            rec_map[p["id"]] = post_chat(urls[0], pl)
        rec_res = [
            compare_responses(
                p["id"],
                rec_map[p["id"]],
                post_chat(urls[1], build_payload("mock", p, 32, 5, 0.0, 42)),
                expect_json="response_format" in p,
                json_schema=extract_schema(p),
            )
            for p in prompts
        ]
        ok_rec, _ = evaluate_suite(rec_res, max_kl=0.05, min_cosine=0.99, min_token_match=1.0)
        if not ok_rec:
            print("SELF-TEST FAIL (two-pass ref-file comparison failed)", file=sys.stderr)
            return 1

        # Negative controls: validate_ref_doc rejects mismatched settings, non-finite floats, and malformed choices.
        bad_doc = {
            "ref_model": "mock-a",
            "max_tokens": 32,
            "top_logprobs": 5,
            "temperature": 0.0,
            "seed": 42,
            "reasoning_effort": "none",
            "responses": rec_map,
        }
        for bad_candidate in (
            bad_doc,
            {
                "ref_model": "mock-a",
                "max_tokens": 64,
                "top_logprobs": 5,
                "temperature": float("nan"),
                "seed": 42,
                "reasoning_effort": "none",
                "responses": rec_map,
            },
            {
                "ref_model": "mock-a",
                "max_tokens": 64,
                "top_logprobs": 5,
                "temperature": 0.0,
                "seed": 42,
                "reasoning_effort": "none",
                "responses": {p["id"]: "not-a-dict" for p in prompts},
            },
            {
                "ref_model": "mock-a",
                "max_tokens": 64,
                "top_logprobs": 5,
                "temperature": 0.0,
                "seed": 42,
                "reasoning_effort": "none",
                "responses": {p["id"]: {"choices": [None]} for p in prompts},
            },
            {
                "ref_model": "mock-a",
                "max_tokens": 64,
                "top_logprobs": 5,
                "temperature": 0.0,
                "seed": 42,
                "reasoning_effort": "none",
                "responses": {p["id"]: {"choices": [{"message": {}}]} for p in prompts},
            },
        ):
            try:
                validate_ref_doc(
                    bad_candidate,
                    prompts=prompts,
                    max_tokens=64,
                    top_logprobs=5,
                    temperature=0.0,
                    seed=42,
                    reasoning_effort="none",
                )
                print("SELF-TEST FAIL (malformed/mismatched ref-file accepted)", file=sys.stderr)
                return 1
            except ValueError:
                pass

        # Verify divergence diagnostics (`near_tie_flip` + prefix_aligned_steps).
        near_tie_ref = {
            "choices": [
                {
                    "message": {"content": "A"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "bytes": [65],
                                "logprob": -0.68,
                                "top_logprobs": [
                                    {"token": "A", "bytes": [65], "logprob": -0.68},
                                    {"token": "B", "bytes": [66], "logprob": -0.70},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        near_tie_cand = {
            "choices": [
                {
                    "message": {"content": "B"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "B",
                                "bytes": [66],
                                "logprob": -0.69,
                                "top_logprobs": [
                                    {"token": "B", "bytes": [66], "logprob": -0.69},
                                    {"token": "A", "bytes": [65], "logprob": -0.70},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        nt_res = compare_responses(
            "near_tie_probe", near_tie_ref, near_tie_cand, require_top_logprobs=True
        )
        nt_diag = nt_res.get("first_divergence_diagnostics")
        if (
            nt_res.get("prefix_aligned_steps") != 1
            or not isinstance(nt_diag, dict)
            or nt_diag.get("near_tie_flip") is not True
        ):
            print(f"SELF-TEST FAIL (near_tie_flip diag): {nt_res}", file=sys.stderr)
            return 1

        # Negative control: identical distribution with a different sampled choice
        # (no rank inversion) must NOT be labeled `near_tie_flip`.
        same_dist_cand = {
            "choices": [
                {
                    "message": {"content": "B"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "B",
                                "bytes": [66],
                                "logprob": -0.70,
                                "top_logprobs": [
                                    {"token": "A", "bytes": [65], "logprob": -0.68},
                                    {"token": "B", "bytes": [66], "logprob": -0.70},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        sd_res = compare_responses(
            "same_dist_diff_sample", near_tie_ref, same_dist_cand, require_top_logprobs=True
        )
        sd_diag = sd_res.get("first_divergence_diagnostics")
        if not isinstance(sd_diag, dict) or sd_diag.get("near_tie_flip") is not False:
            print(f"SELF-TEST FAIL (false positive near_tie_flip): {sd_res}", file=sys.stderr)
            return 1

        # Negative control: NaN/Infinity JSON values must fail JSON & schema checks.
        nan_resp = {
            "choices": [
                {
                    "message": {"content": '{"score": NaN}'},
                    "logprobs": {
                        "content": [
                            {
                                "token": "{",
                                "bytes": [123],
                                "logprob": -0.1,
                                "top_logprobs": [{"token": "{", "bytes": [123], "logprob": -0.1}],
                            }
                        ]
                    },
                }
            ]
        }
        nan_res = compare_responses(
            "nan_json_probe",
            nan_resp,
            nan_resp,
            expect_json=True,
            json_schema={"type": "object", "properties": {"score": {"type": "number"}}},
            require_top_logprobs=True,
        )
        if nan_res.get("json_valid") is not False or validate_json_schema(
            float("nan"), {"type": "number"}
        ):
            print(f"SELF-TEST FAIL (NaN JSON accepted): {nan_res}", file=sys.stderr)
            return 1

        # Negative controls: overflow float `1e400` without numeric subschema must
        # fail JSON validation; huge 400-digit integer must not crash `validate_json_schema`;
        # exact-zero reordered ties must NOT be labeled a strict `near_tie_flip`.
        inf_resp = {
            "choices": [
                {
                    "message": {"content": '{"score": 1e400}'},
                    "logprobs": {
                        "content": [
                            {
                                "token": "{",
                                "bytes": [123],
                                "logprob": -0.1,
                                "top_logprobs": [{"token": "{", "bytes": [123], "logprob": -0.1}],
                            }
                        ]
                    },
                }
            ]
        }
        inf_res = compare_responses(
            "inf_float_probe", inf_resp, inf_resp, expect_json=True, require_top_logprobs=True
        )
        if inf_res.get("json_valid") is not False:
            print(f"SELF-TEST FAIL (1e400 accepted without schema): {inf_res}", file=sys.stderr)
            return 1
        huge_int_resp = {
            "choices": [
                {
                    "message": {"content": '{"score": ' + ("1" + "0" * 400) + "}"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "{",
                                "bytes": [123],
                                "logprob": -0.1,
                                "top_logprobs": [{"token": "{", "bytes": [123], "logprob": -0.1}],
                            }
                        ]
                    },
                }
            ]
        }
        huge_res = compare_responses(
            "huge_int_probe",
            huge_int_resp,
            huge_int_resp,
            expect_json=True,
            json_schema={"type": "object", "properties": {"score": {"type": "number"}}},
            require_top_logprobs=True,
        )
        if huge_res.get("json_valid") is not True:
            print(f"SELF-TEST FAIL (huge integer crashed/rejected): {huge_res}", file=sys.stderr)
            return 1
        exact_tie_a = {
            "choices": [
                {
                    "message": {"content": "A"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "bytes": [65],
                                "logprob": -0.693147,
                                "top_logprobs": [
                                    {"token": "A", "bytes": [65], "logprob": -0.693147},
                                    {"token": "B", "bytes": [66], "logprob": -0.693147},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        exact_tie_b = {
            "choices": [
                {
                    "message": {"content": "B"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "B",
                                "bytes": [66],
                                "logprob": -0.693147,
                                "top_logprobs": [
                                    {"token": "B", "bytes": [66], "logprob": -0.693147},
                                    {"token": "A", "bytes": [65], "logprob": -0.693147},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        et_res = compare_responses(
            "exact_tie_probe", exact_tie_a, exact_tie_b, require_top_logprobs=True
        )
        if (et_res.get("first_divergence_diagnostics") or {}).get("near_tie_flip") is not False:
            print(f"SELF-TEST FAIL (exact zero tie labeled flip): {et_res}", file=sys.stderr)
            return 1

        # Verify sweep-length prompt generation (including distinct 64 vs 100) and
        # negative validation (including non-ASCII Unicode digits).
        sweeps = parse_sweep_lengths("64,100,256,1024")
        sweep_prompts = build_sweep_prompts(sweeps)
        if (
            len(sweep_prompts) != 4
            or sweep_prompts[0]["id"] != "sweep_len_64"
            or sweep_prompts[0]["messages"][0]["content"]
            == sweep_prompts[1]["messages"][0]["content"]
            or len(sweep_prompts[1]["messages"][0]["content"])
            <= len(sweep_prompts[0]["messages"][0]["content"])
        ):
            print("SELF-TEST FAIL (sweep prompts 64 vs 100)", file=sys.stderr)
            return 1
        for bad_sweep in ("0", "32", "256,256", "abc", "300000", "\u0662\u0665\u0666"):
            try:
                parse_sweep_lengths(bad_sweep)
                print(f"SELF-TEST FAIL (bad sweep accepted): {bad_sweep}", file=sys.stderr)
                return 1
            except ValueError:
                pass

        # Verify repeatability rejects empty prompt suites and numerical logprob drift.
        try:
            run_repeatability(
                cand_url=urls[0],
                cand_model="mock-a",
                cand_api_key=None,
                prompts=[],
                max_tokens=64,
                top_logprobs=5,
                temperature=0.0,
                seed=42,
                trials=2,
                reasoning_effort="none",
            )
            print("SELF-TEST FAIL (empty repeatability suite accepted)", file=sys.stderr)
            return 1
        except ValueError:
            pass

        lp_hi = {
            "choices": [
                {
                    "message": {"content": "A"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "bytes": [65],
                                "logprob": math.log(0.95),
                                "top_logprobs": [
                                    {"token": "A", "bytes": [65], "logprob": math.log(0.95)},
                                    {"token": "B", "bytes": [66], "logprob": math.log(0.05)},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        lp_lo = {
            "choices": [
                {
                    "message": {"content": "A"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "bytes": [65],
                                "logprob": math.log(0.05),
                                "top_logprobs": [
                                    {"token": "A", "bytes": [65], "logprob": math.log(0.05)},
                                    {"token": "B", "bytes": [66], "logprob": math.log(0.95)},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        if logprob_records_exact_equal(lp_hi, lp_lo, require_top_logprobs=True):
            print("SELF-TEST FAIL (repeatability logprob drift accepted)", file=sys.stderr)
            return 1
        if not logprob_records_exact_equal(lp_hi, lp_hi, require_top_logprobs=True):
            print("SELF-TEST FAIL (identical logprobs rejected)", file=sys.stderr)
            return 1

        # Verify validate_ref_doc rejects mismatched sweep_lengths.
        try:
            validate_ref_doc(
                {
                    "ref_model": "mock-a",
                    "max_tokens": 64,
                    "top_logprobs": 5,
                    "temperature": 0.0,
                    "seed": 42,
                    "reasoning_effort": "none",
                    "sweep_lengths": [256],
                    "responses": rec_map,
                },
                prompts=prompts,
                max_tokens=64,
                top_logprobs=5,
                temperature=0.0,
                seed=42,
                reasoning_effort="none",
                sweep_lengths=[256, 1024],
            )
            print("SELF-TEST FAIL (mismatched sweep_lengths accepted)", file=sys.stderr)
            return 1
        except ValueError:
            pass

        # Verify repeatability check passes on deterministic mock server.
        rep_ok, rep_summary = run_repeatability(
            cand_url=urls[0],
            cand_model="mock-a",
            cand_api_key=None,
            prompts=prompts[:1],
            max_tokens=64,
            top_logprobs=5,
            temperature=0.7,
            seed=42,
            trials=3,
            reasoning_effort="none",
        )
        if not rep_ok:
            print(f"SELF-TEST FAIL (repeatability): {rep_summary}", file=sys.stderr)
            return 1

        # Negative control: live repeatability server returning identical tokens
        # with drifting logprobs (0.95 vs 0.05) MUST fail `run_repeatability`.
        toggle_state = {"n": 0}

        class ToggleLpHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                toggle_state["n"] += 1
                resp = lp_hi if (toggle_state["n"] % 2 == 1) else lp_lo
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        toggle_srv = socketserver.TCPServer(("127.0.0.1", 0), ToggleLpHandler)
        threading.Thread(target=toggle_srv.serve_forever, daemon=True).start()
        servers.append(toggle_srv)
        thost, tport = toggle_srv.server_address
        rep_drift_ok, rep_drift_summary = run_repeatability(
            cand_url=f"http://{thost}:{tport}",
            cand_model="mock-drift-lp",
            cand_api_key=None,
            prompts=prompts[:1],
            max_tokens=16,
            top_logprobs=2,
            temperature=0.0,
            seed=42,
            trials=2,
            reasoning_effort="none",
        )
        if rep_drift_ok:
            print(
                f"SELF-TEST FAIL (repeatability accepted drifting logprobs): {rep_drift_summary}",
                file=sys.stderr,
            )
            return 1

        print(
            json.dumps(
                {
                    "self_test": "ok",
                    "identical_passed": ok_same,
                    "drift_detected": not ok_drift,
                    "two_pass_ref_passed": ok_rec,
                    "near_tie_diag_passed": True,
                    "sweep_lengths_passed": True,
                    "repeatability_passed": rep_ok,
                    "negative_controls_rejected": True,
                    "prompts_checked": len(same_res),
                },
                indent=2,
            )
        )
        return 0
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()


def run_repeatability(
    *,
    cand_url: str,
    cand_model: str,
    cand_api_key: str | None,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    top_logprobs: int,
    temperature: float,
    seed: int,
    trials: int,
    reasoning_effort: str,
) -> tuple[bool, dict[str, Any]]:
    """Verify repeated calls with identical `(temperature, seed)` produce exact
    byte-identical token streams and finite matching logprobs, plus a contrast
    `seed + 1` finite sanity probe."""
    if trials < 2 or trials > 16:
        raise ValueError(f"--trials {trials} outside supported range 2..=16")
    if not prompts:
        raise ValueError("repeatability requires at least one prompt")
    results: list[dict[str, Any]] = []
    all_ok = True
    for idx, item in enumerate(prompts):
        pid = str(item.get("id", f"prompt_{idx}"))
        expect_json = "response_format" in item
        schema = extract_schema(item)
        pl = build_payload(
            cand_model,
            item,
            max_tokens,
            top_logprobs,
            temperature,
            seed,
            reasoning_effort,
        )
        base = post_chat(cand_url, pl, api_key=cand_api_key)
        trial_comparisons: list[dict[str, Any]] = []
        for t in range(1, trials):
            again = post_chat(cand_url, pl, api_key=cand_api_key)
            cmp = compare_responses(
                f"{pid}#trial{t}",
                base,
                again,
                expect_json=expect_json,
                json_schema=schema,
                require_top_logprobs=top_logprobs > 0,
            )
            exact_lp = logprob_records_exact_equal(
                base, again, require_top_logprobs=top_logprobs > 0
            )
            cmp["exact_logprobs_match"] = exact_lp
            trial_ok = (
                cmp["has_scored_tokens"]
                and cmp["exact_token_match_rate"] == 1.0
                and cmp["text_identical"]
                and exact_lp
                and cmp["json_valid"] is not False
            )
            all_ok = all_ok and trial_ok
            trial_comparisons.append(cmp)
        # Contrast probe at seed + 1: verify finite logprobs and non-empty output.
        pl_alt = build_payload(
            cand_model,
            item,
            max_tokens,
            top_logprobs,
            temperature,
            seed + 1,
            reasoning_effort,
        )
        alt = post_chat(cand_url, pl_alt, api_key=cand_api_key)
        alt_cmp = compare_responses(
            f"{pid}#seed+1",
            alt,
            alt,
            expect_json=expect_json,
            json_schema=schema,
            require_top_logprobs=top_logprobs > 0,
        )
        alt_ok = alt_cmp["has_scored_tokens"] and alt_cmp["json_valid"] is not False
        all_ok = all_ok and alt_ok
        results.append(
            {
                "id": pid,
                "trials": trials,
                "seed": seed,
                "temperature": temperature,
                "contrast_seed_ok": alt_ok,
                "comparisons": trial_comparisons,
            }
        )
    return all_ok, {
        "passed": all_ok,
        "mode": "repeatability",
        "trials": trials,
        "temperature": temperature,
        "seed": seed,
        "prompts": len(results),
        "results": results,
    }


def validate_ref_doc(
    ref_doc: Any,
    *,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    top_logprobs: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    sweep_lengths: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fail-closed validation of a recorded `--ref-file` against compare settings."""
    if not isinstance(ref_doc, dict):
        raise ValueError("--ref-file must contain a JSON object")
    responses = ref_doc.get("responses")
    if not isinstance(responses, dict):
        raise ValueError("--ref-file missing 'responses' object")
    expected_settings = {
        "max_tokens": max_tokens,
        "top_logprobs": top_logprobs,
        "temperature": temperature,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
    }
    for key, want in expected_settings.items():
        if key not in ref_doc:
            raise ValueError(f"--ref-file missing required recorded setting {key!r}")
        got = ref_doc[key]
        if isinstance(want, float):
            if (
                not isinstance(got, (int, float))
                or isinstance(got, bool)
                or not math.isfinite(float(got))
                or not math.isfinite(want)
                or abs(float(got) - want) > 1e-9
            ):
                raise ValueError(f"--ref-file {key}={got!r} != compare {want!r}")
        elif got != want:
            raise ValueError(f"--ref-file {key}={got!r} != compare {want!r}")
    want_sweeps = sweep_lengths or []
    got_sweeps = ref_doc.get("sweep_lengths", [])
    if got_sweeps != want_sweeps:
        raise ValueError(
            f"--ref-file sweep_lengths={got_sweeps!r} != compare {want_sweeps!r}"
        )
    out: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(prompts):
        pid = str(item.get("id", f"prompt_{idx}"))
        if pid not in responses:
            raise ValueError(f"prompt {pid!r} missing from --ref-file")
        entry = responses[pid]
        choices = entry.get("choices") if isinstance(entry, dict) else None
        msg = choices[0].get("message") if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else None
        lp = choices[0].get("logprobs") if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else None
        usage = entry.get("usage") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
            or not isinstance(msg, dict)
            or not isinstance(msg.get("content"), str)
            or (lp is not None and not isinstance(lp, dict))
            or (usage is not None and not isinstance(usage, dict))
        ):
            raise ValueError(
                f"--ref-file response for {pid!r} is malformed (expected OpenAI chat object with string choices[0].message.content)"
            )
        out[pid] = entry
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Differential logprob, token, and prefix-cache parity harness for Slipstone."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline self-test with in-process mock OpenAI servers.",
    )
    sub = parser.add_subparsers(dest="mode")

    for name in ("record", "compare", "prefix", "repeatability"):
        sp = sub.add_parser(name)
        if name == "record":
            sp.add_argument("--ref-url", required=True)
            sp.add_argument("--ref-model", required=True)
            sp.add_argument("--ref-api-key", default=None)
            sp.add_argument("--prompts-file", default=None)
            sp.add_argument(
                "--sweep-lengths",
                default=None,
                help="Comma-separated target prompt token lengths (e.g. 256,1024,4096).",
            )
            sp.add_argument("--max-tokens", type=int, default=64)
            sp.add_argument("--top-logprobs", type=int, default=10)
            sp.add_argument("--temperature", type=float, default=0.0)
            sp.add_argument("--seed", type=int, default=42)
            sp.add_argument("--reasoning-effort", default="none")
            sp.add_argument("--out", required=True)
            continue
        if name == "repeatability":
            sp.add_argument("--cand-url", required=True)
            sp.add_argument("--cand-model", required=True)
            sp.add_argument("--cand-api-key", default=None)
            sp.add_argument("--prompts-file", default=None)
            sp.add_argument(
                "--sweep-lengths",
                default=None,
                help="Comma-separated target prompt token lengths (e.g. 256,1024,4096).",
            )
            sp.add_argument("--max-tokens", type=int, default=64)
            sp.add_argument("--top-logprobs", type=int, default=10)
            sp.add_argument("--temperature", type=float, default=0.7)
            sp.add_argument("--seed", type=int, default=42)
            sp.add_argument("--trials", type=int, default=3)
            sp.add_argument("--reasoning-effort", default="none")
            sp.add_argument("--out", default=None)
            continue
        if name == "compare":
            sp.add_argument("--ref-url", default=None)
            sp.add_argument("--ref-model", default=None)
            sp.add_argument("--ref-api-key", default=None)
            sp.add_argument(
                "--ref-file",
                default=None,
                help="Previously recorded reference JSON from `diff_parity.py record` (for single-GPU two-pass comparison).",
            )
        sp.add_argument("--cand-url", required=True)
        sp.add_argument("--cand-model", required=True)
        sp.add_argument("--cand-api-key", default=None)
        sp.add_argument("--prompts-file", default=None)
        sp.add_argument(
            "--sweep-lengths",
            default=None,
            help="Comma-separated target prompt token lengths (e.g. 256,1024,4096).",
        )
        sp.add_argument("--max-tokens", type=int, default=64)
        sp.add_argument("--top-logprobs", type=int, default=10)
        sp.add_argument("--temperature", type=float, default=0.0)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--max-kl", type=float, default=0.05)
        sp.add_argument("--max-chosen-diff", type=float, default=0.25)
        sp.add_argument("--min-cosine", type=float, default=0.99)
        sp.add_argument("--min-token-match", type=float, default=0.95)
        sp.add_argument("--reasoning-effort", default="none")
        sp.add_argument("--out", default=None)

    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.mode:
        parser.print_help()
        return 2

    try:
        sweep_lengths = parse_sweep_lengths(getattr(args, "sweep_lengths", None))
        prompts = load_prompts(args.prompts_file, sweep_lengths=sweep_lengths)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: invalid prompts/sweep configuration: {exc}", file=sys.stderr)
        return 2
    results: list[dict[str, Any]] = []

    if args.mode == "repeatability":
        try:
            ok, summary = run_repeatability(
                cand_url=args.cand_url,
                cand_model=args.cand_model,
                cand_api_key=args.cand_api_key,
                prompts=prompts,
                max_tokens=args.max_tokens,
                top_logprobs=args.top_logprobs,
                temperature=args.temperature,
                seed=args.seed,
                trials=args.trials,
                reasoning_effort=args.reasoning_effort,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        rendered = json.dumps(summary, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(rendered + "\n")
        print(rendered)
        return 0 if ok else 1

    if args.mode == "record":
        recorded: dict[str, Any] = {
            "ref_model": args.ref_model,
            "max_tokens": args.max_tokens,
            "top_logprobs": args.top_logprobs,
            "temperature": args.temperature,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "sweep_lengths": sweep_lengths,
            "responses": {},
        }
        for idx, item in enumerate(prompts):
            pid = str(item.get("id", f"prompt_{idx}"))
            ref_pl = build_payload(
                args.ref_model,
                item,
                args.max_tokens,
                args.top_logprobs,
                args.temperature,
                args.seed,
                args.reasoning_effort,
            )
            recorded["responses"][pid] = post_chat(
                args.ref_url, ref_pl, api_key=args.ref_api_key
            )
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(recorded, fh, indent=2)
            fh.write("\n")
        print(json.dumps({"recorded": len(recorded["responses"]), "out": args.out}, indent=2))
        return 0

    if args.mode == "compare":
        ref_map: dict[str, dict[str, Any]] | None = None
        if args.ref_file and (args.ref_url or args.ref_model):
            print(
                "ERROR: pass either --ref-file OR --ref-url/--ref-model, not both",
                file=sys.stderr,
            )
            return 2
        if args.ref_file:
            try:
                with open(args.ref_file, encoding="utf-8") as fh:
                    ref_doc = json.load(fh)
                ref_map = validate_ref_doc(
                    ref_doc,
                    prompts=prompts,
                    max_tokens=args.max_tokens,
                    top_logprobs=args.top_logprobs,
                    temperature=args.temperature,
                    seed=args.seed,
                    reasoning_effort=args.reasoning_effort,
                    sweep_lengths=sweep_lengths,
                )
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                print(f"ERROR: invalid --ref-file: {exc}", file=sys.stderr)
                return 2
        elif not args.ref_url or not args.ref_model:
            print(
                "ERROR: compare requires either --ref-file or both --ref-url and --ref-model",
                file=sys.stderr,
            )
            return 2

        for item in prompts:
            pid = str(item.get("id", f"prompt_{len(results)}"))
            expect_json = "response_format" in item
            schema = extract_schema(item)
            if ref_map is not None:
                if pid not in ref_map:
                    print(f"ERROR: prompt {pid!r} missing from --ref-file", file=sys.stderr)
                    return 2
                ref_resp = ref_map[pid]
            else:
                ref_pl = build_payload(
                    args.ref_model,
                    item,
                    args.max_tokens,
                    args.top_logprobs,
                    args.temperature,
                    args.seed,
                    args.reasoning_effort,
                )
                ref_resp = post_chat(args.ref_url, ref_pl, api_key=args.ref_api_key)
            cand_pl = build_payload(
                args.cand_model,
                item,
                args.max_tokens,
                args.top_logprobs,
                args.temperature,
                args.seed,
                args.reasoning_effort,
            )
            cand_resp = post_chat(args.cand_url, cand_pl, api_key=args.cand_api_key)
            results.append(
                compare_responses(
                    pid,
                    ref_resp,
                    cand_resp,
                    expect_json=expect_json,
                    json_schema=schema,
                    require_top_logprobs=args.top_logprobs > 0,
                )
            )
    else:
        for idx, item in enumerate(prompts):
            pid = str(item.get("id", f"prompt_{idx}"))
            expect_json = "response_format" in item
            schema = extract_schema(item)
            pl = build_payload(
                args.cand_model,
                item,
                args.max_tokens,
                args.top_logprobs,
                args.temperature,
                args.seed,
                args.reasoning_effort,
            )
            scope_cold = hashlib.sha256(f"diff-cold-{pid}-{time.time_ns()}".encode()).hexdigest()
            scope_warm = hashlib.sha256(f"diff-warm-{pid}-{time.time_ns()}".encode()).hexdigest()
            cold = post_chat(
                args.cand_url,
                pl,
                api_key=args.cand_api_key,
                extra_headers={"X-Slipstone-Scope": scope_cold},
            )
            # Warm pass 1 populates the scope's prefix cache; pass 2 measures the warm hit.
            _ = post_chat(
                args.cand_url,
                pl,
                api_key=args.cand_api_key,
                extra_headers={"X-Slipstone-Scope": scope_warm},
            )
            warm = post_chat(
                args.cand_url,
                pl,
                api_key=args.cand_api_key,
                extra_headers={"X-Slipstone-Scope": scope_warm},
            )
            results.append(
                compare_responses(
                    pid,
                    cold,
                    warm,
                    expect_json=expect_json,
                    json_schema=schema,
                    require_warm_cache=True,
                    require_top_logprobs=args.top_logprobs > 0,
                )
            )

    passed, summary = evaluate_suite(
        results,
        max_kl=args.max_kl,
        min_cosine=args.min_cosine,
        min_token_match=args.min_token_match,
        max_chosen_diff=args.max_chosen_diff,
    )
    rendered = json.dumps(summary, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
