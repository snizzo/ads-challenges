#!/usr/bin/env python3
"""Convert the generated continent/year PNG frames into light WebP copies for the globe page.

Reads   <site>/frames/frames/<continent>/y<YEAR>_<NNNNN>_.png   (originals, never modified)
Writes  <site>/frames-web/full/<continent>/<YEAR>.webp           (1344px, for the lightbox)
        <site>/frames-web/thumb/<continent>/<YEAR>.webp          (448px, for the side panel)
        <site>/frames-web/manifest.json                          ({continent: [years...]})

When a year has several variants (y1910_00001_, y1910_00002_, ...) the lowest number wins.
Already-converted frames are skipped unless the source PNG is newer, so re-running is cheap.
Usage: python3 build_frames.py [site_root]
"""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = Path(sys.argv[1] if len(sys.argv) > 1 else "/var/www/carbonfootprint.mlem.ovh/public")
SRC = SITE / "frames" / "frames"
OUT = SITE / "frames-web"
SIZES = {"full": (1344, 80), "thumb": (448, 72)}  # name: (width, webp quality)
NAME = re.compile(r"^y(\d{4})_(\d+)_\.png$")


def pick_frames():
    """{continent: {year: png_path}} choosing the lowest variant number per year."""
    out = {}
    for cdir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        best = {}
        for f in cdir.iterdir():
            m = NAME.match(f.name)
            if not m:
                continue
            year, var = int(m.group(1)), int(m.group(2))
            if year not in best or var < best[year][0]:
                best[year] = (var, f)
        out[cdir.name] = {y: f for y, (_, f) in sorted(best.items())}
    return out


def convert(job):
    src, dst, width, q = job
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.webp")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale={width}:-2",
         "-c:v", "libwebp", "-quality", str(q), "-compression_level", "4", str(tmp)],
        check=True)
    tmp.replace(dst)
    return 1


def main():
    frames = pick_frames()
    jobs = [(src, OUT / size / cont / f"{year}.webp", w, q)
            for cont, years in frames.items()
            for year, src in years.items()
            for size, (w, q) in SIZES.items()]
    with ThreadPoolExecutor(max_workers=2) as ex:
        done = sum(ex.map(convert, jobs))
    manifest = {cont: sorted(years) for cont, years in frames.items()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print(f"{done} converted, {len(jobs) - done} up to date; "
          + ", ".join(f"{c} {y[0]}-{y[-1]} ({len(y)})" for c, y in manifest.items()))


if __name__ == "__main__":
    main()
