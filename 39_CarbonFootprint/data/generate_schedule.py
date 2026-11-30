import pandas as pd
import numpy as np
import json

# 1. Carica il dataset OWID (locale o diretto da GitHub)
URL_OWID = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
try:
    df = pd.read_csv("owid-co2-data.csv")
    print("Dataset caricato da file locale.")
except FileNotFoundError:
    print("Scaricamento dataset da GitHub in corso...")
    df = pd.read_csv(URL_OWID)

# 2. Filtra dal 1850 al 2024 (175 anni)
START_YEAR = 1850
END_YEAR = 2024
TOTAL_FRAMES = 1440  # 3 minuti esatti a 8 FPS

world = df[(df["country"] == "World") & (df["year"] >= START_YEAR) & (df["year"] <= END_YEAR)].copy()
world = world.sort_values("year").reset_index(drop=True)

# Riempi eventuali NaN con interpolazione lineare
cols = ["co2", "coal_co2", "oil_co2", "gas_co2", "temperature_change_from_co2", "co2_growth_abs"]
for c in cols:
    world[c] = world[c].interpolate(method="linear").bfill().ffill()

# Normalizza tra 0 e 1 per guidare i parametri visivi
def norm(series):
    return (series - series.min()) / (series.max() - series.min() + 1e-9)

world["co2_norm"] = norm(world["co2"])
world["temp_norm"] = norm(world["temperature_change_from_co2"])
world["growth_norm"] = norm(world["co2_growth_abs"].abs())

# 3. Funzione che costruisce il prompt visivo guidato dai dati reali dell'anno
def build_prompt_for_row(row):
    year = int(row["year"])
    co2_n = row["co2_norm"]
    temp_n = row["temp_norm"]
    
    # Evoluzione dell'età della ragazza (da bambina 1850 ad anziana 2024)
    if year < 1885:
        character = "a 8-year-old anime girl with a simple vintage dress, walking forward in profile view"
        region = "lush green European countryside, distant early brick factory chimneys"
    elif year < 1920:
        character = "a 18-year-old young anime woman with braided hair and early 20th century coat, walking forward"
        region = "cobblestone industrial European and North American city, iron bridges, steam trains"
    elif year < 1960:
        character = "a 32-year-old anime woman wearing mid-century clothes, walking forward steadily"
        region = "sprawling North American highways, steel refineries, heavy industrial skyline"
    elif year < 1995:
        character = "a 55-year-old mature anime woman with silver streaks in her hair, walking forward"
        region = "dense global metropolis, deforestation edge meeting concrete highways, glowing city lights"
    else:
        character = "a 80-year-old elderly anime woman with white hair and weathered coat, walking forward"
        region = "massive futuristic Asian megacity skyline, wind turbines and solar towers on the horizon"

    # Atmosfera e colori guidati direttamente da CO2 e Temperatura del dataset
    if temp_n < 0.25:
        atmosphere = "clear crisp blue sky, fresh morning sunlight, vibrant emerald grass, clean air"
    elif temp_n < 0.55:
        atmosphere = "hazy golden afternoon sky, light industrial smoke drifting, warm amber lighting"
    elif temp_n < 0.80:
        atmosphere = "thick orange smog horizon, dramatic crimson sunset, dense atmospheric haze, heat shimmer"
    else:
        atmosphere = "intense fiery red and violet twilight sky, glowing particulate dust, dramatic climate storm clouds, hopeful sunbeams breaking through"

    # Peso dinamico dello smog basato sul valore esatto di co2_norm
    smog_weight = round(0.6 + co2_n * 0.9, 2)
    
    style = "masterpiece anime film still, Makoto Shinkai and Studio Ghibli inspired art style, cel shaded, highly detailed background, cinematic wide shot, flowing wind"
    
    return f"{style}, {character}, {region}, {atmosphere}, (atmospheric haze and smoke:{smog_weight}), year {year}"

# 4. Campiona 1 keyframe ogni 16 frame (90 keyframe totali su 1440 frame -> fluido e leggero per FizzNodes)
STEP = 16
prompt_lines = []
denoise_lines = []

for frame in range(0, TOTAL_FRAMES, STEP):
    # Trova l'indice dell'anno corrispondente a questo frame
    progress = frame / (TOTAL_FRAMES - 1)
    idx = min(int(round(progress * (len(world) - 1))), len(world) - 1)
    row = world.iloc[idx]
    
    prompt_text = build_prompt_for_row(row).replace('"', "'")
    prompt_lines.append(f'"{frame}" : "{prompt_text}",')
    
    # Il denoising strength (quanto muta il frame rispetto al precedente) aumenta nei periodi di forte crescita CO2
    # Range sicuro per morphing fluido senza distruggere la ragazza: 0.36 -> 0.48
    denoise_val = round(0.36 + (row["growth_norm"] * 0.12), 3)
    denoise_lines.append(f"{frame}:({denoise_val})")

# Rimuovi l'ultima virgola dall'ultimo prompt
prompt_lines[-1] = prompt_lines[-1].rstrip(",")

with open("prompts_schedule.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(prompt_lines))

with open("denoise_schedule.txt", "w", encoding="utf-8") as f:
    f.write(", ".join(denoise_lines))

print("Fatto! Generati 'prompts_schedule.txt' e 'denoise_schedule.txt' per 1440 frame.")