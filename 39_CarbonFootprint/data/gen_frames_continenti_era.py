#!/usr/bin/env python3
"""
Genera i keyframe del video, un gruppo per continente, chiamando l'API di ComfyUI.

Per ogni continente:
  - la scena (paesaggio) e' diversa, ma la RAGAZZA e la struttura del prompt sono comuni;
  - la variabile guida e' cumulative_co2 di quel continente (righe aggregate di OWID:
    Africa, Asia, Europe, North America, South America, Oceania);
  - il valore normalizzato in [0, 1] e' il peso di ConditioningAverage tra il prompt
    "pulito" (0) e quello "smog" (1).

Normalizzazione (--norm):
  common (default)  s = (valore / massimo tra i continenti nell'ultimo anno) ** gamma
                    -> i continenti sono CONFRONTABILI: l'Africa resta quasi pulita.
  own               s = ((v - v_inizio) / (v_fine - v_inizio)) ** gamma, per ciascun continente
                    -> ogni continente arriva allo smog massimo: si perde il confronto.

Uso:
    python gen_frames_continenti.py --csv owid-co2-data.csv --test
    python gen_frames_continenti.py --csv owid-co2-data.csv --step 5
    python gen_frames_continenti.py --csv owid-co2-data.csv --only Europe,Asia --gamma 0.5

Solo libreria standard. ComfyUI deve essere in esecuzione.
"""
import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# --- Parametri fissi: NON cambiarli a meta' run, altrimenti i frame non sono coerenti ---
CKPT = "Juggernaut_RunDiffusionPhoto2_Lightning_4Steps.safetensors"
WIDTH, HEIGHT = 1344, 768
STEPS, CFG = 5, 1.5
SAMPLER, SCHEDULER = "euler", "sgm_uniform"
NEGATIVE = "photorealistic, 3d render, deformed, blurry, bad anatomy, text, watermark"

COMMON = (
    "anime film still, Makoto Shinkai style, cel shaded, wide shot, "
    "an 8-year-old girl with short brown bob hair and a teal dress, seen from behind, "
    "walking on a road"
)
SMOG = "(thick smog:1.4), grey polluted sky, dark heavy air"

# scene: elementi strutturali IDENTICI nei due prompt (per tenere stabile la composizione)
# green: vegetazione/cielo del prompt pulito; dead: vegetazione del prompt inquinato
CONTINENTS = {
    "Europe": dict(
        slug="europe",
        scene="through European countryside, stone farmhouses, distant brick factory chimneys",
        green="lush green grass, clear blue sky, morning sunlight",
        dead="dead dry grass"),
    "Asia": dict(
        slug="asia",
        scene="between terraced rice fields, plains in the distance, distant tall city towers, factory chimneys",
        green="lush green rice, clear blue sky, morning sunlight",
        dead="dead withered crops"),
    "Africa": dict(
        slug="africa",
        scene="through open savanna, acacia trees, red earth road, distant factory chimneys",
        green="golden-green grass, clear blue sky, warm morning sunlight",
        dead="cracked dry earth, bare dead trees"),
    "North America": dict(
        slug="north_america",
        scene="through prairie farmland, grain silos, power lines, pine forest on the horizon, distant factory chimneys",
        green="lush green fields, clear blue sky, morning sunlight",
        dead="dead dry grass"),
    "South America": dict(
        slug="south_america",
        scene="through green plains, tropical trees, mountains in the distance, distant factory chimneys",
        green="lush vibrant vegetation, clear blue sky, morning sunlight",
        dead="dead brown vegetation, burnt trees"),
    "Oceania": dict(
        slug="oceania",
        scene="along a coastal scrubland road, eucalyptus trees, ocean in the distance, distant factory chimneys",
        green="green grass, clear blue sky, bright sunlight",
        dead="dry scorched grass"),
}


# Epoca: poche fasce, identiche nei due prompt. Cambia solo cosa passa sulla strada.
# (Il NUMERO dell'anno non va nel prompt: SDXL non lo capisce.)
ERAS = [
    (1900, "a horse-drawn cart far down the road"),
    (1950, "an old vintage car far down the road"),
    (2000, "a few cars far down the road"),
    (9999, "modern cars far down the road"),
]


def era_phrase(year):
    for limit, phrase in ERAS:
        if year < limit:
            return phrase


def prompts_for(name, year=None):
    c = CONTINENTS[name]
    era = f", {era_phrase(year)}" if year is not None else ""
    clean = f"{COMMON} {c['scene']}{era}, {c['green']}"
    smog = f"{COMMON} {c['scene']}{era}, {c['dead']}, {SMOG}"
    return clean, smog


def load_all(csv_path, column):
    """Legge le righe aggregate dei continenti: {continente: {anno: valore}}."""
    data = {name: {} for name in CONTINENTS}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["country"]
            if name not in data:
                continue
            raw = row.get(column, "")
            if raw == "":
                continue
            data[name][int(row["year"])] = float(raw)
    missing = [n for n, v in data.items() if not v]
    if missing:
        sys.exit(f"Nessun dato nella colonna {column} per: {', '.join(missing)}")
    return data


def build_series(data, start, end, step, gamma, norm):
    # massimo comune: valore piu' alto tra i continenti nell'ultimo anno disponibile <= end
    last = {}
    for name, vals in data.items():
        ys = [y for y in vals if start <= y <= end]
        if not ys:
            sys.exit(f"{name}: nessun dato tra {start} e {end}.")
        last[name] = max(ys)
    vmax = max(data[n][last[n]] for n in data)

    out = {}
    for name, vals in data.items():
        years = sorted(y for y in vals if start <= y <= end)
        v0, v1 = vals[years[0]], vals[years[-1]]
        if norm == "own" and v1 == v0:
            sys.exit(f"{name}: valore iniziale e finale uguali, impossibile normalizzare.")
        picked = years[::step]
        if picked[-1] != years[-1]:
            picked.append(years[-1])
        rows = []
        for y in picked:
            v = vals[y]
            s = (v / vmax) if norm == "common" else (v - v0) / (v1 - v0)
            s = max(0.0, min(1.0, s)) ** gamma
            rows.append((y, v, s))
        out[name] = rows
    return out


def build_graph(clean, smog, strength, prefix, seed):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["1", 1]}},
        "3": {"class_type": "EmptyLatentImage",
              "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": clean, "clip": ["1", 1]}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": smog, "clip": ["1", 1]}},
        "20": {"class_type": "ConditioningAverage",
               "inputs": {"conditioning_to": ["11", 0], "conditioning_from": ["10", 0],
                          "conditioning_to_strength": round(strength, 4)}},
        "30": {"class_type": "KSampler",
               "inputs": {"model": ["1", 0], "positive": ["20", 0], "negative": ["2", 0],
                          "latent_image": ["3", 0], "seed": seed, "steps": STEPS, "cfg": CFG,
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


def resolve_names(arg):
    if arg.lower() == "all":
        return list(CONTINENTS)
    wanted = [a.strip().lower() for a in arg.split(",") if a.strip()]
    names = []
    for w in wanted:
        hit = [n for n, c in CONTINENTS.items() if w in (n.lower(), c["slug"])]
        if not hit:
            sys.exit(f"Continente sconosciuto: {w}. Validi: {', '.join(CONTINENTS)}")
        names.append(hit[0])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="percorso di owid-co2-data.csv")
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--start", type=int, default=1850)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--step", type=int, default=1, help="un keyframe ogni N anni (es. 5)")
    ap.add_argument("--column", default="cumulative_co2")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="1.0 = lineare; <1 amplifica le variazioni iniziali (es. 0.5)")
    ap.add_argument("--norm", choices=["common", "own"], default="common")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--era", action="store_true", help="aggiunge al prompt un elemento d'epoca (carro/auto)")
    ap.add_argument("--only", default="all", help="es. Europe,Asia oppure all")
    ap.add_argument("--test", action="store_true", help="solo 5 anni equidistanti per continente")
    args = ap.parse_args()

    names = resolve_names(args.only)
    series = build_series(load_all(args.csv, args.column), args.start, args.end,
                          max(1, args.step), args.gamma, args.norm)

    # La "partitura" va salvata: serve per la documentazione e per l'Rmd
    with open("schedule_continenti.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["continent", "year", args.column, "strength"])
        for n in CONTINENTS:
            for y, v, s in series[n]:
                w.writerow([n, y, v, round(s, 5)])
    print(f"norm={args.norm} gamma={args.gamma} step={args.step}. Salvato schedule_continenti.csv")

    total = sum(len(series[n]) if not args.test else min(5, len(series[n])) for n in names)
    count = 0
    for name in names:
        slug = CONTINENTS[name]["slug"]
        rows = series[name]
        if args.test:
            n = min(5, len(rows))
            idx = sorted({round(i * (len(rows) - 1) / max(1, n - 1)) for i in range(n)})
            rows = [rows[i] for i in idx]

        done_file = Path(f"done_{slug}.txt")
        done = set(done_file.read_text().split()) if done_file.exists() and not args.test else set()

        for year, v, s in rows:
            count += 1
            if str(year) in done:
                continue
            t0 = time.time()
            clean, smog = prompts_for(name, year if args.era else None)
            prefix = f"{'test' if args.test else 'frames'}/{slug}/y{year}"
            run_one(args.server, build_graph(clean, smog, s, prefix, args.seed))
            if not args.test:
                with done_file.open("a") as f:
                    f.write(f"{year}\n")
            print(f"[{count}/{total}] {name:13s} {year}  strength={s:.3f}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
