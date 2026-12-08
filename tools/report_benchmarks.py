#!/usr/bin/env python3
"""Aggregate 2-round GSM8K-100 + HumanEval-164 benchmark results across VRAM tiers."""
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "results/gemma/benchmarks")

CONFIGS = [
    ("stock-ncmoe28", ["stock-ncmoe28-r1", "stock-ncmoe28-r2"]),
    ("engine-lfu1100", ["engine-lfu1100-r1", "engine-lfu1100-r2"]),
    ("stock-ncmoe24", ["stock-ncmoe24", "stock-ncmoe24-r2"]),
    ("engine-lfu3000", ["engine-lfu3000", "engine-lfu3000-r2"]),
    ("stock-ncmoe20", ["stock-ncmoe20", "stock-ncmoe20-r2"]),
    ("stock-cache4600", ["stock-cache4600", "stock-cache4600-r2"]),
    ("engine-lfu4600", ["engine-lfu4600", "engine-lfu4600-r2"]),
]


def load_group(prefixes, bench):
    rows = [json.load(open(os.path.join(DIR, f"{p}-{bench}.json"))) for p in prefixes]
    dec = [r["decode_tps"] for r in rows]
    pre = [r["prefill_tps_mean"] for r in rows]
    acc = [r["accuracy"] * 100.0 for r in rows]
    vram = max(r["peak_vram_mib"] for r in rows)
    wall = [r["wall_time_s"] for r in rows]
    spread = (max(dec) - min(dec)) / 2.0
    return {
        "decode_mean": st.mean(dec),
        "decode_spread": spread,
        "decode_vals": dec,
        "prefill_mean": st.mean(pre),
        "acc_mean": st.mean(acc),
        "acc_vals": acc,
        "vram_mib": vram,
        "wall_mean": st.mean(wall),
    }


def main():
    summary = {}
    for bench in ("gsm8k", "humaneval"):
        print(f"\n=== {bench.upper()} (n=2 balanced alternating rounds) ===")
        summary[bench] = {}
        for label, prefixes in CONFIGS:
            s = load_group(prefixes, bench)
            summary[bench][label] = s
            print(
                f"  {label:16s} | VRAM {s['vram_mib']:4d} MiB | "
                f"decode {s['decode_mean']:6.2f} ±{s['decode_spread']:4.2f} tok/s "
                f"({s['decode_vals'][0]:.2f}, {s['decode_vals'][1]:.2f}) | "
                f"acc {s['acc_mean']:5.1f}% ({s['acc_vals'][0]:.1f}%, {s['acc_vals'][1]:.1f}%) | "
                f"prefill {s['prefill_mean']:5.1f} | wall {s['wall_mean']:6.1f}s"
            )

    print("\n=== TIER COMPARISON (Engine vs Best Stock <= VRAM) ===")
    tiers = [
        ("4.0 GB", "engine-lfu1100", ["stock-ncmoe28"]),
        ("5.9 GB", "engine-lfu3000", ["stock-ncmoe24"]),
        ("7.5 GB", "engine-lfu4600", ["stock-ncmoe20", "stock-cache4600"]),
    ]
    for tier, eng, stocks in tiers:
        print(f"\n  {tier}:")
        for bench in ("gsm8k", "humaneval"):
            e = summary[bench][eng]
            best_s_name = max(stocks, key=lambda n: summary[bench][n]["decode_mean"])
            s = summary[bench][best_s_name]
            gain = (e["decode_mean"] / s["decode_mean"] - 1.0) * 100.0
            ratio = e["decode_mean"] / s["decode_mean"]
            print(
                f"    {bench:9s}: {s['decode_mean']:.2f} ({best_s_name}) -> {e['decode_mean']:.2f} tok/s "
                f"(+{gain:.1f}% / {ratio:.2f}x) | acc {s['acc_mean']:.1f}% -> {e['acc_mean']:.1f}%"
            )


if __name__ == "__main__":
    main()
