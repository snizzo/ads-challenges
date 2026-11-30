#!/usr/bin/env python3
"""Build globe-data.json for the Three.js CO2 globe.

Sources:
  data/owid-co2-data.csv      (OWID co2, annual, excl. land-use change)
  data/country-coords.json    (mledoze: cca3 -> lat/lon/region)

Output:
  globe-data.json  (self-contained, inlined into globe.html)
"""
import csv
import json
import sys

DATA_CSV = "data/owid-co2-data.csv"
COORDS_JSON = "data/country-coords.json"
OUT_JSON = "globe-data.json"

# Full year vector the globe animates over.
START_YEAR, END_YEAR = 1750, 2025
YEARS = list(range(START_YEAR, END_YEAR + 1))

# Drop territories with negligible emissions (tiny islands, Antarctica at the pole).
MIN_MAX_EM = 0.1  # Mt CO2

# mledoze world regions -> hex colors (distinct, dark-scheme friendly).
REGION_COLORS = {
    "Africa": "#ff6d5a",
    "Americas": "#4ecdc4",
    "Asia": "#ffd166",
    "Europe": "#c792ea",
    "Oceania": "#9be1c4",
}


def load_coords():
    """cca3 -> {name, lat, lon, region}."""
    with open(COORDS_JSON, encoding="utf-8") as f:
        countries = json.load(f)
    coords = {}
    for c in countries:
        cca3 = c.get("cca3")
        latlng = c.get("latlng")
        if not cca3 or not latlng:
            continue
        name = c.get("name", {}).get("common", cca3)
        region = c.get("region", "Unknown")
        coords[cca3] = {
            "name": name,
            "lat": float(latlng[0]),
            "lon": float(latlng[1]),
            "region": region,
        }
    return coords


def load_emissions():
    """iso_code -> {year: co2} (co2 column, excl. land-use change)."""
    em = {}
    with open(DATA_CSV, newline="") as f:
        for row in csv.DictReader(f):
            iso = row.get("iso_code")
            if not iso:  # aggregate regions have no iso_code
                continue
            y = row.get("year")
            if y is None or y == "":
                continue
            try:
                yr = int(y)
            except ValueError:
                continue
            c = row.get("co2")
            if c is None or c == "":
                continue
            try:
                val = float(c)
            except ValueError:
                continue
            em.setdefault(iso, {})[yr] = val
    return em


def main():
    coords = load_coords()
    em = load_emissions()

    country_list = []
    global_by_year = {yr: 0.0 for yr in YEARS}
    matched, unmatched = [], []

    for iso, per_year in em.items():
        if iso not in coords:
            unmatched.append(iso)
            continue
        info = coords[iso]
        max_em = max((v for v in per_year.values() if v is not None), default=0.0)
        if max_em < MIN_MAX_EM:
            continue  # negligible / Antarctica
        # Emissions aligned to the full year vector; None where missing.
        series = [per_year.get(yr) for yr in YEARS]
        country_list.append({
            "name": info["name"],
            "iso3": iso,
            "lat": info["lat"],
            "lon": info["lon"],
            "region": info["region"],
            "em": series,
        })
        # Global total per year (na.rm).
        for yr, v in per_year.items():
            if START_YEAR <= yr <= END_YEAR:
                global_by_year[yr] += v

    country_list.sort(key=lambda c: (c["region"], c["name"]))

    global_list = [
        {"year": yr, "co2": round(global_by_year[yr], 4)}
        for yr in YEARS
    ]

    out = {
        "years": YEARS,
        "regions": {r: c for r, c in REGION_COLORS.items()},
        "countries": country_list,
        "global": global_list,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f)

    # Report
    with_em = sum(1 for c in country_list if any(v is not None for v in c["em"]))
    print(f"countries with coords+emissions: {len(country_list)} (with data: {with_em})")
    print(f"unmatched iso_code in CO2 data: {len(unmatched)} -> {sorted(unmatched)}")
    print(f"year span: {START_YEAR}-{END_YEAR} ({len(YEARS)} years)")
    print(f"global max co2: {max(g['co2'] for g in global_list):.1f} Mt "
          f"in {max(global_list, key=lambda g: g['co2'])['year']}")
    print(f"wrote {OUT_JSON} ({__import__('os').path.getsize(OUT_JSON)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
