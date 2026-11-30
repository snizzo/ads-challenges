#!/usr/bin/env python3
"""Build borders.json for the Three.js globe: country outlines + region-tinted fills.

Source: Natural Earth 50m admin-0 countries (simplified).
Matched to emissions data by ISO_A3 -> iso3, so fills use the same region colors
as the towers.

Notes:
  * Natural Earth marks France and Norway with ISO_A3 = '-99' (a known NE quirk).
    Map those placeholders to their real ISO codes so they get fills.
  * Polygons are Douglas-Peucker simplified (in lon/lat) before projecting to the
    sphere, to keep the inlined file size reasonable while staying recognizable.

Output:
  borders.json  (inlined into globe.html)
"""
import json
import math
import sys

NE_GEOJSON = "/tmp/ne50.geojson"
GLOBE_DATA = "globe-data.json"
OUT = "borders.json"

# Natural Earth uses '-99' for these; map ADMIN name -> real ISO code used by emissions data.
NINE_NINETY_MAP = {"France": "FRA", "Norway": "NOR"}


# ---------------------------------------------------------------- Douglas-Peucker
def perpendicular_distance(p, a, b):
    x, y = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(x - ax, y - ay)
    return abs(dy * x - dx * y + bx * ay - by * ax) / math.hypot(dx, dy)


def douglas_peucker(points, epsilon):
    """points: list of (x, y). Returns simplified list (open)."""
    if len(points) < 3:
        return points
    dmax, index = 0.0, -1
    end = points[-1]
    for i in range(1, len(points) - 1):
        d = perpendicular_distance(points[i], points[0], end)
        if d > dmax:
            dmax, index = d, i
    if dmax > epsilon:
        left = douglas_peucker(points[:index + 1], epsilon)
        right = douglas_peucker(points[index:], epsilon)
        return left[:-1] + right
    return [points[0], end]


def simplify_ring(ring, epsilon):
    """ring: [[lon,lat],...], possibly closed (first==last). Return simplified ring.

    epsilon <= 0 keeps the full ring: shared borders between neighbouring countries
    must stay identical vertex-for-vertex, so simplification must be skipped (or
    shared vertices will be dropped differently per country and the lines will not
    connect).
    """
    pts = [(lon, lat) for lon, lat in ring]
    closed = pts[0] == pts[-1]
    if closed:
        pts = pts[:-1]
    if epsilon > 0:
        simp = douglas_peucker(pts, epsilon)
    else:
        # Keep every point, but snap to a 0.1 deg grid and drop consecutive
        # duplicate vertices. This is deterministic per point, so identical shared
        # border rings come out identical and the lines connect.
        pts = [(round(lon, 1), round(lat, 1)) for lon, lat in pts]
        simp = [pts[0]]
        for p in pts[1:]:
            if p != simp[-1]:
                simp.append(p)
        if simp[-1] == simp[0]:
            simp.pop()
        if not simp:
            simp = [pts[0]]
        # Drop near-collinear middle vertices (deterministic per ring).
        pruned = [simp[0]]
        for i in range(1, len(simp) - 1):
            ax, ay = pruned[-1]
            bx, by = simp[i]
            cx, cy = simp[i + 1]
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(cross) > 1e-10:
                pruned.append(simp[i])
        pruned.append(simp[-1])
        simp = pruned
    if closed and simp:
        simp.append(simp[0])
    return simp


# ---------------------------------------------------------------- projection
def lonlat_to_3d(lon, lat):
    phi = math.radians(lat)
    theta = math.radians(lon)
    return [-math.cos(phi) * math.cos(theta),
            math.sin(phi),
            math.cos(phi) * math.sin(theta)]


def ring_to_3d(ring):
    return [v for lon, lat in ring for v in lonlat_to_3d(lon, lat)]


def centroid_3d(ring):
    n = len(ring)
    sl = sum(r[0] for r in ring) / n
    sp = sum(r[1] for r in ring) / n
    return lonlat_to_3d(sl, sp)


def fan_triangles(ring):
    c = centroid_3d(ring)
    pts = []
    for i in range(1, len(ring) - 1):
        for v in (ring[0], ring[i], ring[i + 1]):
            lon, lat = v
            pts += lonlat_to_3d(lon, lat)
    return c, pts


# ---------------------------------------------------------------- main
def process(epsilon=0.0, fill_epsilon=0.6):
    d = json.load(open(GLOBE_DATA, encoding="utf-8"))
    colors = d["regions"]
    iso3_to_region = {c["iso3"]: c["region"] for c in d["countries"]}

    ne = json.load(open(NE_GEOJSON, encoding="utf-8"))

    fills = []
    borders = []

    for f in ne["features"]:
        iso3 = f["properties"].get("ISO_A3")
        if iso3 == "-99":
            iso3 = NINE_NINETY_MAP.get(f["properties"].get("ADMIN"))
            if not iso3:
                continue
        if iso3 not in iso3_to_region:
            continue

        region = iso3_to_region[iso3]
        color = colors.get(region, "#888888")
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]

        positions = []
        for poly in polys:
            for ri, ring in enumerate(poly):
                ring = simplify_ring(ring, epsilon)
                if len(ring) < 3:
                    continue
                # borders: every ring (outer + holes)
                borders += ring_to_3d(ring)
                # fill: outer ring only (fan). Slightly coarser so the file stays
                # small; the fill sits just under the border lines and the radial
                # gap hides any tiny mismatch.
                if ri == 0:
                    fill_ring = simplify_ring(ring, fill_epsilon)
                    if len(fill_ring) >= 3:
                        _, tri = fan_triangles(fill_ring)
                        positions += tri

        fills.append({"iso3": iso3, "region": region, "color": color, "positions": positions})

    out = {"fills": fills, "borders": borders}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))

    nverts = sum(len(x["positions"]) // 3 for x in fills)
    nfill_iso = sum(1 for x in fills if x["positions"])
    import os
    print(f"epsilon={epsilon} fill_epsilon={fill_epsilon}")
    print(f"fills: {len(fills)} countries ({nfill_iso} with area), {nverts} triangle verts")
    print(f"border line segments: {len(borders) // 2}")
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    fill_eps = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    sys.exit(process(eps, fill_eps))
