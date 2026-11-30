#!/usr/bin/env python3
"""
Genera i keyframe del video chiamando l'API di ComfyUI.

Variabile guida: emissioni cumulative globali di CO2 (riga "World" del dataset OWID),
normalizzate in [0, 1] sull'intervallo scelto. Il valore normalizzato diventa
il peso del nodo ConditioningAverage tra il prompt "pulito" (0) e quello "smog" (1).
"""
import argparse
import csv
import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

CKPT = "Juggernaut_RunDiffusionPhoto2_Lightning_4Steps.safetensors"
SEED = 120
WIDTH, HEIGHT = 1344, 768
STEPS, CFG = 5, 1.5
SAMPLER, SCHEDULER = "euler", "sgm_uniform"

BASE = (
    "anime film still, Makoto Shinkai style, cel shaded, wide shot, "
    "an 8-year-old girl with short brown bob hair and a teal dress, seen from behind, "
    "walking on a dirt road through countryside, distant brick factory chimneys"
)
PROMPT_CLEAN = BASE + ", lush green grass, clear blue sky, morning sunlight"
PROMPT_SMOG = BASE + ", dead dry grass, (thick smog:1.4), grey polluted sky, dark heavy air"
NEGATIVE = "photorealistic, 3d render, deformed, blurry, bad anatomy, text, watermark"


def load_series(csv_path, year_from, year_to, column, gamma):
    values = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["country"] != "World":
                continue
            raw = row.get(column, "")
            if raw == "":
                continue
            values[int(row["year"])] = float(raw)

    years = [y for y in sorted(values) if year_from <= y <= year_to]
    if not years:
        sys.exit(f"Nessun dato per 'World' in {year_from}-{year_to} nella colonna {column}.")

    lo, hi = values[years[0]], values[years[-1]]
    if hi == lo:
        sys.exit("Valore iniziale e finale uguali: impossibile normalizzare.")

    series = []
    for y in years:
        s = (values[y] - lo) / (hi - lo)
        s = max(0.0, min(1.0, s)) ** gamma
        series.append((y, values[y], s))
    return series


def build_graph(strength, prefix):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["1", 1]}},
        "3": {"class_type": "EmptyLatentImage",
              "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT_CLEAN, "clip": ["1", 1]}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT_SMOG, "clip": ["1", 1]}},
        "20": {"class_type": "ConditioningAverage",
               "inputs": {"conditioning_to": ["11", 0], "conditioning_from": ["10", 0],
                          "conditioning_to_strength": round(strength, 4)}},
        "30": {"class_type": "KSampler",
               "inputs": {"model": ["1", 0], "positive": ["20", 0], "negative": ["2", 0],
                          "latent_image": ["3", 0], "seed": SEED, "steps": STEPS, "cfg": CFG,
                          "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0}},
        "40": {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["1", 2]}},
        "50": {"class_type": "SaveImage", "inputs": {"images": ["40", 0], "filename_prefix": prefix}},
    }


def http_json(url, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def run_one(server, graph, timeout=900):
    try:
        pid = http_json(f"{server}/prompt", {"prompt": graph})["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit(f"ComfyUI ha rifiutato il workflow:\n{e.read().decode('utf-8', 'replace')}")
    t0 = time.time()
    while time.time() - t0 < timeout:
        hist = http_json(f"{server}/history/{pid}")
        if pid in hist:
            status = hist[pid].get("status", {})
            if status.get("status_str") == "error":
                sys.exit(f"Errore in ComfyUI: {json.dumps(status)[:800]}")
            return
        time.sleep(0.5)
    sys.exit("Timeout in attesa di ComfyUI.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="percorso di owid-co2-data.csv")
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--start", type=int, default=1850)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--column", default="cumulative_co2")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="1.0 = lineare; <1 amplifica le variazioni iniziali (es. 0.5 = radice)")
    ap.add_argument("--test", action="store_true", help="solo 10 anni equidistanti")
    args = ap.parse_args()

    series = load_series(args.csv, args.start, args.end, args.column, args.gamma)

    # La "partitura" va salvata: serve anche per la documentazione e per l'Rmd
    with open("schedule.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", args.column, "strength"])
        w.writerows(series)
    print(f"Anni: {series[0][0]}-{series[-1][0]} ({len(series)}), gamma={args.gamma}. "
          f"Salvato schedule.csv")

    if args.test:
        n = 10
        idx = sorted({round(i * (len(series) - 1) / (n - 1)) for i in range(n)})
        series = [series[i] for i in idx]

    done_file = Path("done_years.txt")
    done = set(done_file.read_text().split()) if done_file.exists() and not args.test else set()

    for i, (year, raw, s) in enumerate(series, 1):
        tag = f"{year}"
        if tag in done:
            continue
        t0 = time.time()
        prefix = ("test/" if args.test else "frames/") + f"y{year}"
        run_one(args.server, build_graph(s, prefix))
        if not args.test:
            with done_file.open("a") as f:
                f.write(tag + "\n")
        print(f"[{i}/{len(series)}] {year}  strength={s:.3f}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
