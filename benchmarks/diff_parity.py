#!/usr/bin/env python3
"""Zero-dependency differential parity harness for Slipstone vs vLLM / llama-server.

Compares per-token OpenAI `/v1/chat/completions` `logprobs` and `top_logprobs`,
exact token identity, argmax margins, symmetric KL / Jensen-Shannon divergence,
probability cosine similarity, JSON-schema validity, and prefix-cache hit parity.

Examples:
  # Cross-engine differential parity (e.g., vLLM or llama-server vs Slipstone)
  python3 benchmarks/diff_parity.py compare \
      --ref-url http://127.0.0.1:8000 --ref-model bonsai-27b \
      --cand-url http://127.0.0.1:8080 --cand-model bonsai-27b \
      --top-logprobs 10 --max-tokens 64

  # Single-endpoint cold vs warm prefix-cache parity check
  python3 benchmarks/diff_parity.py prefix \
      --cand-url http://127.0.0.1:8080 --cand-model bonsai-27b \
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


def top_distribution(entry: dict[str, Any]) -> dict[str, float]:
    dist: dict[str, float] = {}
    tops = entry.get("top_logprobs") or []
    if not tops and "token" in entry and "logprob" in entry:
        tops = [{"token": entry["token"], "logprob": entry["logprob"]}]
    for item in tops:
        tok = str(item.get("token", ""))
        lp = float(item.get("logprob", -9999.0))
        if math.isfinite(lp):
            dist[tok] = math.exp(min(0.0, lp))
    return dist


def compare_distributions(
    ref_dist: dict[str, float], cand_dist: dict[str, float], eps: float = 1e-12
) -> tuple[float, float, float]:
    keys = sorted(set(ref_dist.keys()) | set(cand_dist.keys()))
    if not keys:
        return 0.0, 0.0, 1.0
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
) -> dict[str, Any]:
    ref_text, ref_recs, ref_cached = extract_token_records(ref_resp)
    cand_text, cand_recs, cand_cached = extract_token_records(cand_resp)
    n_ref = len(ref_recs)
    n_cand = len(cand_recs)
    n_cmp = min(n_ref, n_cand)
    matches = 0
    first_div: int | None = None
    max_abs_lp = 0.0
    kl_vals: list[float] = []
    js_vals: list[float] = []
    cos_vals: list[float] = []
    margins: list[float] = []

    for i in range(n_cmp):
        r = ref_recs[i]
        c = cand_recs[i]
        r_tok = str(r.get("token", ""))
        c_tok = str(c.get("token", ""))
        if r_tok == c_tok:
            matches += 1
        elif first_div is None:
            first_div = i
        r_lp = float(r.get("logprob", -9999.0))
        c_lp = float(c.get("logprob", -9999.0))
        if math.isfinite(r_lp) and math.isfinite(c_lp):
            max_abs_lp = max(max_abs_lp, abs(r_lp - c_lp))
        skl, js, cos = compare_distributions(top_distribution(r), top_distribution(c))
        kl_vals.append(skl)
        js_vals.append(js)
        cos_vals.append(cos)
        m = argmax_margin(r)
        if m is not None:
            margins.append(m)

    if first_div is None and n_ref != n_cand:
        first_div = n_cmp

    denom = max(n_ref, n_cand)
    exact_rate = (matches / denom) if denom > 0 else (1.0 if ref_text == cand_text else 0.0)
    json_valid: bool | None = None
    if expect_json:
        try:
            json.loads(cand_text)
            json_valid = True
        except json.JSONDecodeError:
            json_valid = False

    return {
        "id": prompt_id,
        "ref_tokens": n_ref,
        "cand_tokens": n_cand,
        "exact_token_match_rate": round(exact_rate, 6),
        "first_divergence_pos": first_div,
        "max_abs_chosen_logprob_diff": round(max_abs_lp, 6),
        "mean_sym_kl_nats": round(sum(kl_vals) / len(kl_vals), 6) if kl_vals else 0.0,
        "max_js_divergence_nats": round(max(js_vals), 6) if js_vals else 0.0,
        "min_prob_cosine": round(min(cos_vals), 6) if cos_vals else 1.0,
        "mean_ref_argmax_margin": round(sum(margins) / len(margins), 6) if margins else None,
        "ref_cached_tokens": ref_cached,
        "cand_cached_tokens": cand_cached,
        "text_identical": ref_text == cand_text,
        "json_valid": json_valid,
    }


def load_prompts(path: str | None) -> list[dict[str, Any]]:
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
    if "response_format" in item:
        payload["response_format"] = item["response_format"]
    return payload


def evaluate_suite(
    results: list[dict[str, Any]],
    max_kl: float,
    min_cosine: float,
    min_token_match: float,
) -> tuple[bool, dict[str, Any]]:
    worst_kl = max((r["mean_sym_kl_nats"] for r in results), default=0.0)
    worst_cos = min((r["min_prob_cosine"] for r in results), default=1.0)
    worst_match = min((r["exact_token_match_rate"] for r in results), default=1.0)
    bad_json = any(r["json_valid"] is False for r in results)
    passed = (
        worst_kl <= max_kl
        and worst_cos >= min_cosine
        and worst_match >= min_token_match
        and not bad_json
    )
    summary = {
        "passed": passed,
        "prompts": len(results),
        "worst_mean_sym_kl_nats": worst_kl,
        "worst_min_prob_cosine": worst_cos,
        "worst_exact_token_match_rate": worst_match,
        "thresholds": {
            "max_kl": max_kl,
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
            same_res.append(compare_responses(p["id"], r1, r2, "response_format" in p))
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

        print(
            json.dumps(
                {
                    "self_test": "ok",
                    "identical_passed": ok_same,
                    "drift_detected": not ok_drift,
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

    for name in ("compare", "prefix"):
        sp = sub.add_parser(name)
        if name == "compare":
            sp.add_argument("--ref-url", required=True)
            sp.add_argument("--ref-model", required=True)
            sp.add_argument("--ref-api-key", default=None)
        sp.add_argument("--cand-url", required=True)
        sp.add_argument("--cand-model", required=True)
        sp.add_argument("--cand-api-key", default=None)
        sp.add_argument("--prompts-file", default=None)
        sp.add_argument("--max-tokens", type=int, default=64)
        sp.add_argument("--top-logprobs", type=int, default=10)
        sp.add_argument("--temperature", type=float, default=0.0)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--max-kl", type=float, default=0.05)
        sp.add_argument("--min-cosine", type=float, default=0.99)
        sp.add_argument("--min-token-match", type=float, default=0.95)
        sp.add_argument("--out", default=None)

    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.mode:
        parser.print_help()
        return 2

    prompts = load_prompts(args.prompts_file)
    results: list[dict[str, Any]] = []

    if args.mode == "compare":
        for item in prompts:
            pid = str(item.get("id", f"prompt_{len(results)}"))
            expect_json = "response_format" in item
            ref_pl = build_payload(
                args.ref_model, item, args.max_tokens, args.top_logprobs, args.temperature, args.seed
            )
            cand_pl = build_payload(
                args.cand_model, item, args.max_tokens, args.top_logprobs, args.temperature, args.seed
            )
            ref_resp = post_chat(args.ref_url, ref_pl, api_key=args.ref_api_key)
            cand_resp = post_chat(args.cand_url, cand_pl, api_key=args.cand_api_key)
            results.append(compare_responses(pid, ref_resp, cand_resp, expect_json))
    else:
        for idx, item in enumerate(prompts):
            pid = str(item.get("id", f"prompt_{idx}"))
            expect_json = "response_format" in item
            pl = build_payload(
                args.cand_model, item, args.max_tokens, args.top_logprobs, args.temperature, args.seed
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
            results.append(compare_responses(pid, cold, warm, expect_json))

    passed, summary = evaluate_suite(
        results,
        max_kl=args.max_kl,
        min_cosine=args.min_cosine,
        min_token_match=args.min_token_match,
    )
    rendered = json.dumps(summary, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
