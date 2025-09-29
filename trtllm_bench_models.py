#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Enhanced TRT-LLM benchmark with reasoning vs non-reasoning comparison.

For each supplied exported model directory it runs two modes:
 1. non_reasoning (greedy, max_tokens=512)
 2. reasoning     (temperature/top_p as provided, max_tokens=2048)

Per mode & prompt it measures:
 - TTFT (time to first token)
 - total latency
 - generated tokens
 - throughput (tokens/sec excluding TTFT if available)
 - GPU memory before/after/delta/peak (best-effort sampled)

Outputs (per model subdir):
  bench_results.csv  (per-run rows with mode column)
  bench_summary.csv  (per-prompt aggregates with mode column)
  summary_modes.csv  (overall aggregates per mode)
  plots/*_{mode}.png (separate plots per mode)

Console prints an overall comparison table per model including both modes.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

try:
    import pynvml  # optional
except Exception:  # noqa: BLE001
    pynvml = None

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def load_prompts() -> List[str]:
    return [
        "Let’s try drawing something fun together!",
        "Great job sharing your toys, that was very kind.",
        "Would you like to start building with blocks now?",
        "I like how you’re listening carefully, keep it up!",
        "Shall we sing a song together?",
        "You did your best, I’m proud of you.",
        "How about we play a little game to practice patience?",
        "Thank you for waiting your turn, that was wonderful.",
        "Let’s take a deep breath and then we can begin.",
        "You’re being very gentle, that makes me happy.",
    ]

def _is_number(x):
    return isinstance(x, (int, float)) and not math.isnan(x)

def _mean_std(values):
    vals = [v for v in values if _is_number(v)]
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.pstdev(vals)

def _percentile(vals, q):
    vals = sorted(v for v in vals if _is_number(v))
    if not vals:
        return float("nan")
    idx = min(len(vals) - 1, max(0, int(round((q / 100.0) * (len(vals) - 1)))))
    return vals[idx]

# --------------------------------------------------------------------------------------
# Args
# --------------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="Comma-separated paths to exported models")
    p.add_argument("--outdir", default="results", help="Root output directory")
    p.add_argument("--reps", type=int, default=3, help="Repetitions per prompt per mode")
    p.add_argument("--temperature", type=float, default=0.7, help="Temperature for reasoning mode")
    p.add_argument("--top-p", type=float, default=0.9, help="Top-p for reasoning mode")
    p.add_argument("--backend", default="tensorrt_llm", choices=["tensorrt_llm", "pytorch"])
    p.add_argument("--tp-size", type=int, default=int(os.environ.get("TP_SIZE", os.environ.get("TENSOR_PARALLEL_SIZE", "1"))))
    p.add_argument("--system-directive", default=os.environ.get("SYSTEM_DIRECTIVE", "/no_think"))
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--remote-code", action="store_true")
    p.add_argument("--no-stream", action="store_true", help="Disable streaming (TTFT will be NaN)")
    return p.parse_args()

# --------------------------------------------------------------------------------------
# GPU helpers
# --------------------------------------------------------------------------------------

def init_nvml():
    if pynvml is None:
        return None
    try:
        pynvml.nvmlInit()
        return pynvml
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] NVML init failed: {e}")
        return None

def gpu_mem_used_mb(nvml, gpu_index=0):
    if nvml is None:
        return float("nan")
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        info = nvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 2)
    except Exception:  # noqa: BLE001
        return float("nan")

# --------------------------------------------------------------------------------------
# Core per-model benchmark
# --------------------------------------------------------------------------------------

def run_for_model(model_path: str, args) -> Dict[str, Any]:
    from tensorrt_llm import SamplingParams, LLM
    from tensorrt_llm.llmapi import KvCacheConfig
    from transformers import AutoTokenizer

    model_path = str(Path(model_path).resolve())
    model_name = Path(model_path).name
    out_dir = Path(args.outdir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ MODEL: {model_name} ================", flush=True)
    print(f"[{datetime.now()}] Loading model from: {model_path}")
    t0_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=args.remote_code)
    kv_cache_config = KvCacheConfig(enable_block_reuse=False)
    llm = LLM(
        model=model_path,
        backend=args.backend,
        max_seq_len=32768,
        max_batch_size=4,
        tensor_parallel_size=args.tp_size,
        kv_cache_config=kv_cache_config,
        disable_overlap_scheduler=True,
    )
    load_time = time.perf_counter() - t0_load
    print(f"[INFO] Load time: {load_time:.3f}s")

    prompts = load_prompts()

    # Warmup (short deterministic)
    warm_msgs = [
        {"role": "system", "content": args.system_directive},
        {"role": "user", "content": "Warmup request."},
    ]
    warm_prompt = tokenizer.apply_chat_template(warm_msgs, tokenize=False, add_generation_prompt=True)
    try:
        llm.generate([warm_prompt], sampling_params=SamplingParams(max_tokens=4, temperature=0.0, add_special_tokens=False))
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] Warmup failed: {e}")

    nvml = init_nvml()

    MODES = [
        {"name": "non_reasoning", "max_tokens": 512, "temperature": 0.0, "top_p": 1.0, "greedy": True},
        {"name": "reasoning", "max_tokens": 2048, "temperature": args.temperature, "top_p": args.top_p, "greedy": False},
    ]

    rows: List[Dict[str, Any]] = []

    for mode in MODES:
        mode_name = mode["name"]
        print(f"\n--- Mode: {mode_name} ---")
        total_runs = len(prompts) * args.reps
        run_id = 0
        for pid, prompt in enumerate(prompts):
            for rep in range(1, args.reps + 1):
                run_id += 1
                print(f"[{datetime.now()}] {mode_name} run {run_id}/{total_runs} prompt {pid+1}/{len(prompts)} rep {rep}", flush=True)

                sampling = SamplingParams(
                    max_tokens=mode["max_tokens"],
                    temperature=mode["temperature"],
                    top_p=mode["top_p"],
                    add_special_tokens=False,
                )

                messages = [
                    {"role": "system", "content": args.system_directive},
                    {"role": "user", "content": prompt},
                ]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

                mem_before = gpu_mem_used_mb(nvml, args.gpu_index)
                t_gen0 = time.perf_counter()
                ttft = float("nan")
                output_text = ""

                if not args.no_stream:
                    try:
                        stream = llm.generate([prompt_text], sampling_params=sampling, stream=True)
                        first_tok_time = None
                        collected = []
                        for step in stream:
                            # step is an iterator over batch items
                            if first_tok_time is None:
                                first_tok_time = time.perf_counter()
                            # capture final text when available
                            for out in step:
                                if out.outputs:
                                    collected = out.outputs
                        t_gen1 = time.perf_counter()
                        if first_tok_time is not None:
                            ttft = first_tok_time - t_gen0
                        if collected:
                            output_text = collected[0].text
                        latency = t_gen1 - t_gen0
                    except Exception as e:  # noqa: BLE001
                        print(f"[WARN] streaming failed fallback non-stream: {e}")
                        res = llm.generate([prompt_text], sampling_params=sampling)
                        t_gen1 = time.perf_counter()
                        latency = t_gen1 - t_gen0
                        output_text = res[0].outputs[0].text if res and res[0].outputs else ""
                else:
                    res = llm.generate([prompt_text], sampling_params=sampling)
                    t_gen1 = time.perf_counter()
                    latency = t_gen1 - t_gen0
                    output_text = res[0].outputs[0].text if res and res[0].outputs else ""

                gen_tokens = len(tokenizer.encode(output_text, add_special_tokens=False)) if output_text else 0
                denom = (latency - ttft) if (_is_number(ttft) and latency > ttft) else latency
                throughput = gen_tokens / max(1e-6, denom)

                mem_after = gpu_mem_used_mb(nvml, args.gpu_index)
                mem_delta = mem_after - mem_before if _is_number(mem_after) and _is_number(mem_before) else float("nan")
                mem_peak = mem_after  # single sample approximation

                rows.append({
                    "model": model_name,
                    "mode": mode_name,
                    "prompt_id": pid,
                    "prompt": prompt,
                    "trial": rep,
                    "ttft_s": ttft,
                    "latency_s": latency,
                    "gen_tokens": gen_tokens,
                    "tokens_per_s": throughput,
                    "mem_before_mb": mem_before,
                    "mem_after_mb": mem_after,
                    "mem_delta_mb": mem_delta,
                    "mem_peak_mb": mem_peak,
                    "output_text": (output_text or "").strip(),
                })

    # Write per-run CSV
    if rows:
        results_csv = out_dir / "bench_results.csv"
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)

    # Aggregate per prompt & mode
    by_key: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        key = (r["mode"], r["prompt_id"])
        by_key.setdefault(key, []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (mode_name, pid), lst in by_key.items():
        m_ttft, s_ttft = _mean_std([x["ttft_s"] for x in lst])
        m_lat, s_lat = _mean_std([x["latency_s"] for x in lst])
        m_tps, s_tps = _mean_std([x["tokens_per_s"] for x in lst])
        m_tok, s_tok = _mean_std([x["gen_tokens"] for x in lst])
        m_dmb, s_dmb = _mean_std([x["mem_delta_mb"] for x in lst])
        m_pmb, s_pmb = _mean_std([x["mem_peak_mb"] for x in lst])
        summary_rows.append({
            "model": model_name,
            "mode": mode_name,
            "prompt_id": pid,
            "prompt": lst[0]["prompt"],
            "runs": len(lst),
            "ttft_mean_s": m_ttft, "ttft_std_s": s_ttft,
            "lat_mean_s": m_lat, "lat_std_s": s_lat,
            "tput_mean_tok_s": m_tps, "tput_std_tok_s": s_tps,
            "gen_tokens_mean": m_tok, "gen_tokens_std": s_tok,
            "mem_delta_mean_mb": m_dmb, "mem_delta_std_mb": s_dmb,
            "mem_peak_mean_mb": m_pmb, "mem_peak_std_mb": s_pmb,
        })

    if summary_rows:
        summary_csv = out_dir / "bench_summary.csv"
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader(); writer.writerows(summary_rows)

    # Overall per mode summary
    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    mode_rows: List[Dict[str, Any]] = []
    for mode_name, lst in by_mode.items():
        def collect(metric):
            return [x[metric] for x in lst]
        mean_ttft, _ = _mean_std(collect("ttft_s"))
        mean_lat, _ = _mean_std(collect("latency_s"))
        mean_tps, _ = _mean_std(collect("tokens_per_s"))
        mean_tok, _ = _mean_std(collect("gen_tokens"))
        mean_dmb, _ = _mean_std(collect("mem_delta_mb"))
        mean_pmb, _ = _mean_std(collect("mem_peak_mb"))
        mode_rows.append({
            "model": model_name,
            "mode": mode_name,
            "runs": len(lst),
            "mean_ttft_s": mean_ttft,
            "mean_latency_s": mean_lat,
            "mean_throughput_tok_s": mean_tps,
            "mean_gen_tokens": mean_tok,
            "mean_mem_delta_mb": mean_dmb,
            "mean_mem_peak_mb": mean_pmb,
        })

    if mode_rows:
        mode_csv = out_dir / "summary_modes.csv"
        with open(mode_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(mode_rows[0].keys()))
            writer.writeheader(); writer.writerows(mode_rows)

    # Plots per mode (using summary_rows)
    def plot_mode(mode_name: str):
        sr = [r for r in summary_rows if r["mode"] == mode_name]
        if not sr:
            return
        sr = sorted(sr, key=lambda x: x["prompt_id"])
        prompts_ordered = [s["prompt"] for s in sr]
        x = np.arange(len(sr))
        def bar(metric_mean, metric_std, ylabel, title, fname):
            means = [s[metric_mean] for s in sr]
            stds = [s[metric_std] for s in sr]
            plt.figure(figsize=(12, 5))
            plt.bar(x, means, yerr=stds, capsize=3)
            plt.xticks(x, [f"{i+1}" for i in range(len(sr))])
            plt.ylabel(ylabel); plt.xlabel("Prompt ID"); plt.title(title)
            plt.tight_layout(); plt.savefig(out_dir / fname); plt.close()
        bar("ttft_mean_s", "ttft_std_s", "TTFT (s)", f"TTFT by Prompt ({mode_name}) — {model_name}", f"ttft_by_prompt_{mode_name}.png")
        bar("lat_mean_s", "lat_std_s", "Latency (s)", f"Latency by Prompt ({mode_name}) — {model_name}", f"latency_by_prompt_{mode_name}.png")
        bar("tput_mean_tok_s", "tput_std_tok_s", "Tokens/s", f"Throughput by Prompt ({mode_name}) — {model_name}", f"throughput_by_prompt_{mode_name}.png")
    for m in ("non_reasoning", "reasoning"):
        plot_mode(m)

    # console comparison
    if mode_rows:
        print(f"\n--- MODE COMPARISON: {model_name} ---")
        hdr = f"{'MODE':15s} | {'runs':>5} | {'mean_ttft':>9} | {'mean_lat':>9} | {'mean_tps':>9} | {'mean_tokens':>11} | {'ΔMB':>8} | {'peakMB':>8}"
        print(hdr)
        print('-' * len(hdr))
        for r in sorted(mode_rows, key=lambda x: x['mode']):
            print(f"{r['mode']:15s} | {r['runs']:5d} | {r['mean_ttft_s']:.4f} | {r['mean_latency_s']:.4f} | {r['mean_throughput_tok_s']:.2f} | {r['mean_gen_tokens']:.2f} | {r['mean_mem_delta_mb']:.1f} | {r['mean_mem_peak_mb']:.1f}")

    return {
        "model": model_name,
        "load_time_s": load_time,
        "modes": mode_rows,
    }

# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    if not models:
        raise SystemExit("No models supplied")

    all_results = []
    t_all0 = time.perf_counter()
    for mp in models:
        if not os.path.isdir(mp):
            print(f"[WARN] Missing model directory: {mp} (skip)")
            continue
        try:
            res = run_for_model(mp, args)
            all_results.append(res)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] Failed model {mp}: {e}")
    t_all1 = time.perf_counter()

    print("\n================ OVERALL COMPARISON ================")
    print(f"Total wall time: {(t_all1 - t_all0):.2f}s for {len(all_results)} model(s)")
    # Flatten per-mode lines
    hdr = f"{'MODEL':30s} | {'MODE':15s} | {'mean_ttft':>9} | {'mean_lat':>9} | {'mean_tps':>9} | {'mean_tokens':>11} | {'ΔMB':>8} | {'peakMB':>8} | {'load_s':>7}"
    print(hdr)
    print('-' * len(hdr))
    for r in all_results:
        model = r['model']
        load_s = r['load_time_s']
        for m in r['modes']:
            print(f"{model[:30]:30s} | {m['mode']:15s} | {m['mean_ttft_s']:.4f} | {m['mean_latency_s']:.4f} | {m['mean_throughput_tok_s']:.2f} | {m['mean_gen_tokens']:.2f} | {m['mean_mem_delta_mb']:.1f} | {m['mean_mem_peak_mb']:.1f} | {load_s:.2f}")

if __name__ == '__main__':
    main()
