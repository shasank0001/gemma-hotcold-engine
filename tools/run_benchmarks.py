#!/usr/bin/env python3
"""Run GSM8K-100 and HumanEval-164 against a single llama-server instance.

Measures both standard task accuracy (GSM8K exact match, HumanEval pass@1)
and inference speed (decode tok/s, prefill tok/s, peak VRAM) across a live
math -> code domain shift.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_vram_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    try:
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def normalize_num(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
        return str(v)
    except ValueError:
        return s


def extract_gsm8k_answer(text):
    # 1. Preferred #### format
    m = re.findall(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return normalize_num(m[-1])
    # 2. \boxed{...}
    m = re.findall(r"\\boxed\{\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\s*\}", text)
    if m:
        return normalize_num(m[-1])
    # 3. ANSWER: ...
    m = re.findall(r"(?:ANSWER|Final Answer)\s*[:=]\s*\*?\*?\$?\s*(-?[\d,]+(?:\.\d+)?)", text, re.I)
    if m:
        return normalize_num(m[-1])
    # 4. Fallback: last number in response
    m = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if m:
        return normalize_num(m[-1])
    return None


def extract_python_code(text, prompt, entry_point):
    # Prefer fenced python block
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    code = blocks[0] if blocks else text

    # If the model only produced the indented body, prepend the original prompt
    if f"def {entry_point}" not in code:
        # Strip leading blank lines; ensure indented if needed
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            code = "\n".join("    " + l if l.strip() else "" for l in lines)
        return prompt + code + "\n"

    # Extract header imports/helpers from prompt before def entry_point
    idx = prompt.find(f"def {entry_point}")
    header = prompt[:idx] if idx > 0 else ""
    return header + "\n" + code + "\n"


def eval_humaneval_item(text, prompt, test, entry_point, timeout_s=5):
    full_code = extract_python_code(text, prompt, entry_point) + "\n\n" + test + f"\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, None
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:200] if err else f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:200]


def summarize(rows, peak_vram, wall_s, cmd, cache_stats):
    tot_n = sum(r["n"] for r in rows)
    tot_t = sum(r["n"] / r["decode_tps"] for r in rows if r["decode_tps"] > 0)
    ok = sum(1 for r in rows if r["correct"])
    # Adaptation quartiles: first 25 vs last 25
    def seg_tps(seg):
        sn = sum(r["n"] for r in seg)
        st = sum(r["n"] / r["decode_tps"] for r in seg if r["decode_tps"] > 0)
        return sn / st if st else 0.0

    return {
        "cmd": cmd,
        "count": len(rows),
        "correct": ok,
        "accuracy": ok / len(rows) if rows else 0.0,
        "decode_tps": tot_n / tot_t if tot_t else 0.0,
        "decode_tps_first25": seg_tps(rows[:25]),
        "decode_tps_last25": seg_tps(rows[-25:]),
        "prefill_tps_mean": sum(r["prefill_tps"] for r in rows) / len(rows) if rows else 0.0,
        "peak_vram_mib": peak_vram,
        "tokens": tot_n,
        "wall_time_s": round(wall_s, 2),
        "cache_stats": cache_stats,
        "rows": rows,
    }


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--gsm8k", default=os.path.join(ROOT, "prompts/benchmarks/gsm8k_100.jsonl"))
    ap.add_argument("--humaneval", default=os.path.join(ROOT, "prompts/benchmarks/humaneval_164.jsonl"))
    ap.add_argument("--gsm8k-max-tokens", type=int, default=384)
    ap.add_argument("--humaneval-max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap per benchmark for smoke testing")
    a = ap.parse_args(argv)

    os.makedirs(a.out_dir, exist_ok=True)
    log_path = os.path.join(a.out_dir, f"{a.name}.server.log")
    cmd = [
        os.path.join(a.bin, "llama-server"),
        "-m", a.model,
        "--port", str(a.port),
        "-np", "1",
        "-c", "4096",
        "--no-webui",
        "--cache-prompt",
        "--temp", "0",
        "--seed", "1",
    ] + extra

    print(f"[{a.name}] Starting server: {' '.join(cmd)}", flush=True)
    with open(log_path, "w") as log:
        srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))

    try:
        for _ in range(300):
            if srv.poll() is not None:
                raise SystemExit(f"server exited {srv.returncode}, see {log_path}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("server not ready")

        print(f"[{a.name}] Server ready.", flush=True)

        # --- 1. GSM8K ---
        gsm_items = [json.loads(l) for l in open(a.gsm8k)]
        if a.limit > 0:
            gsm_items = gsm_items[:a.limit]
        gsm_rows, gsm_peak = [], 0
        t0 = time.time()
        for idx, item in enumerate(gsm_items, 1):
            prompt_text = (
                "Solve the following math problem step by step. "
                "Put your final numeric answer on the last line after #### (for example: #### 42).\n\n"
                f"Question: {item['question']}"
            )
            r = post(
                f"http://127.0.0.1:{a.port}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": prompt_text}],
                    "max_tokens": a.gsm8k_max_tokens,
                    "temperature": 0,
                    "seed": 1,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            t = r["timings"]
            text = (r["choices"][0]["message"].get("reasoning_content") or "") + (r["choices"][0]["message"].get("content") or "")
            pred = extract_gsm8k_answer(text)
            gold = normalize_num(item["answer"])
            ok = pred == gold
            gsm_peak = max(gsm_peak, get_vram_mib())
            gsm_rows.append({
                "id": item["id"],
                "decode_tps": t["predicted_per_second"],
                "prefill_tps": t["prompt_per_second"],
                "n": t["predicted_n"],
                "n_prompt": t["prompt_n"],
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "text": text,
            })
            if idx % 10 == 0 or idx == len(gsm_items):
                acc = sum(x["correct"] for x in gsm_rows) / len(gsm_rows) * 100
                tot_n = sum(x["n"] for x in gsm_rows)
                tot_t = sum(x["n"] / x["decode_tps"] for x in gsm_rows if x["decode_tps"] > 0)
                print(
                    f"[{a.name}] GSM8K {idx}/{len(gsm_items)} | acc={acc:.1f}% | decode={tot_n/tot_t:.2f} tok/s | vram={gsm_peak} MiB",
                    flush=True,
                )
        gsm_wall = time.time() - t0
        stats_mid = [l.strip() for l in open(log_path, errors="replace") if "llama_moe_cache:" in l]
        gsm_out = summarize(gsm_rows, gsm_peak, gsm_wall, cmd, stats_mid)
        with open(os.path.join(a.out_dir, f"{a.name}-gsm8k.json"), "w") as f:
            json.dump(gsm_out, f, indent=1)
        print(
            f"SUMMARY [{a.name}] GSM8K: acc={gsm_out['correct']}/{gsm_out['count']} ({gsm_out['accuracy']*100:.1f}%) "
            f"decode={gsm_out['decode_tps']:.2f} tok/s (first25={gsm_out['decode_tps_first25']:.2f}, last25={gsm_out['decode_tps_last25']:.2f}) "
            f"prefill={gsm_out['prefill_tps_mean']:.1f} VRAM={gsm_peak} MiB wall={gsm_wall:.1f}s",
            flush=True,
        )

        # --- 2. HumanEval (same server instance -> live math->code adaptation) ---
        he_items = [json.loads(l) for l in open(a.humaneval)]
        if a.limit > 0:
            he_items = he_items[:a.limit]
        he_rows, he_peak = [], 0
        t0 = time.time()
        for idx, item in enumerate(he_items, 1):
            prompt_text = (
                "Complete the following Python function. "
                "Return only the Python code inside a ```python code block "
                "(include the function signature and any needed imports).\n\n"
                f"```python\n{item['prompt']}```"
            )
            r = post(
                f"http://127.0.0.1:{a.port}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": prompt_text}],
                    "max_tokens": a.humaneval_max_tokens,
                    "temperature": 0,
                    "seed": 1,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            t = r["timings"]
            text = (r["choices"][0]["message"].get("reasoning_content") or "") + (r["choices"][0]["message"].get("content") or "")
            ok, err = eval_humaneval_item(text, item["prompt"], item["test"], item["entry_point"])
            he_peak = max(he_peak, get_vram_mib())
            he_rows.append({
                "id": item["id"],
                "decode_tps": t["predicted_per_second"],
                "prefill_tps": t["prompt_per_second"],
                "n": t["predicted_n"],
                "n_prompt": t["prompt_n"],
                "correct": ok,
                "error": err,
                "text": text,
            })
            if idx % 10 == 0 or idx == len(he_items):
                acc = sum(x["correct"] for x in he_rows) / len(he_rows) * 100
                tot_n = sum(x["n"] for x in he_rows)
                tot_t = sum(x["n"] / x["decode_tps"] for x in he_rows if x["decode_tps"] > 0)
                print(
                    f"[{a.name}] HumanEval {idx}/{len(he_items)} | pass@1={acc:.1f}% | decode={tot_n/tot_t:.2f} tok/s | vram={he_peak} MiB",
                    flush=True,
                )
        he_wall = time.time() - t0
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()

    stats_end = [l.strip() for l in open(log_path, errors="replace") if "llama_moe_cache:" in l]
    he_out = summarize(he_rows, he_peak, he_wall, cmd, stats_end)
    with open(os.path.join(a.out_dir, f"{a.name}-humaneval.json"), "w") as f:
        json.dump(he_out, f, indent=1)
    print(
        f"SUMMARY [{a.name}] HumanEval: pass@1={he_out['correct']}/{he_out['count']} ({he_out['accuracy']*100:.1f}%) "
        f"decode={he_out['decode_tps']:.2f} tok/s (first25={he_out['decode_tps_first25']:.2f}, last25={he_out['decode_tps_last25']:.2f}) "
        f"prefill={he_out['prefill_tps_mean']:.1f} VRAM={he_peak} MiB wall={he_wall:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
