#!/usr/bin/env python3
"""Cloud-free winter tiles from public Sentinel-2 L2A (Earth Search, AWS).

A pixel is clear when the scene classification has no cloud, cirrus or
shadow there, it is not bright in SWIR (snow is dark there, cloud is not),
it is not much darker than the same place on the other clear days (cloud
shadow on snow) and it is not next to a cloud. For each z11 block, the
newest pass of the last --days days that is almost all clear over it is
the base picture (else the clearest one); other passes only fill where it
is cloudy, so the block doesn't become a patchwork of days. Where every
pass of those days was cloudy, older passes (back to --fill-days) fill in. Natural colour stretched for
snow (up to 1.15 reflectance, gamma 0.6), as the app's Copernicus layer.

Output: XYZ tiles {z}/{x}/{y}.webp (256 px, Web Mercator) from --zmin to
--zmax, plus meta.json with the dates used.

    python winter_tiles.py --out site --days 20
"""

import argparse
import datetime as dt
import io
import json
import math
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from PIL import Image, ImageFilter
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds

STAC = "https://earth-search.aws.element84.com/v1/search"

# Valle d'Aosta with the French massifs and the Valais near the border.
DEFAULT_BBOX = (6.3, 45.2, 8.3, 46.4)
GRANULES = ("32TLR", "32TMR", "31TGM", "31TGL", "32TLS", "32TMS")

# Scene classification: no data, saturated, cloud shadow, cloud medium,
# cloud high, cirrus.
NOT_CLEAR = (0, 1, 3, 8, 9, 10)

# Cloud score under which a pixel counts as clear; an older pass replaces a
# newer pixel only when its score is lower by at least MARGIN.
CLEAR = 15
MARGIN = 10

# A pass darker than SHADOW x the usual brightness is under a cloud shadow;
# the usual brightness is worked out on a grid REF_SCALE times coarser.
SHADOW = 0.55
REF_SCALE = 8

# A pass this clear over a block is used whole before any other; cloud
# masks grow by a ring of CLOUD_RING pixels (odd, ~45 m at zoom 14).
GOOD = 0.9
CLOUD_RING = 15

BLOCK_ZOOM = 11  # work unit: one z11 tile = 2^(zmax-11) z(max) tiles a side
R = 6378137.0
ORIGIN = math.pi * R

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("VSI_CACHE", "TRUE")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def search(bbox, days, today):
    start = today - dt.timedelta(days=days)
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(bbox),
        "datetime": f"{start:%Y-%m-%d}T00:00:00Z/{today:%Y-%m-%d}T23:59:59Z",
        "limit": 500,
    }
    req = urllib.request.Request(
        STAC,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    items = json.load(urllib.request.urlopen(req, timeout=60))["features"]
    out = []
    for f in items:
        if not any(f"_{g}_" in f["id"] for g in GRANULES):
            continue
        p = f["properties"]
        if p.get("eo:cloud_cover", 0) > 95:
            continue
        a = f["assets"]
        off = a["red"].get("raster:bands", [{}])[0].get("offset", 0) or 0
        out.append(
            {
                "id": f["id"],
                "time": p["datetime"],
                "bbox": f["bbox"],
                "red": a["red"]["href"],
                "green": a["green"]["href"],
                "blue": a["blue"]["href"],
                "scl": a["scl"]["href"],
                "swir16": a["swir16"]["href"],
                "offset": off,
            }
        )
    out.sort(key=lambda s: s["time"], reverse=True)
    return out


def tile_bounds(z, x, y):
    """Web Mercator bounds of tile (z, x, y): left, bottom, right, top."""
    size = 2 * ORIGIN / (1 << z)
    left = -ORIGIN + x * size
    top = ORIGIN - y * size
    return left, top - size, left + size, top


def tile_range(bbox, z):
    w, s, e, n = bbox

    def tx(lon):
        return int((lon + 180) / 360 * (1 << z))

    def ty(lat):
        r = math.radians(lat)
        return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (1 << z))

    return tx(w), ty(n), tx(e), ty(s)


def read_into(href, bounds, shape, resampling, dtype, decimate=1):
    """[href] (a UTM COG) warped onto the Web Mercator grid [bounds] x
    [shape]; None when the file doesn't reach it. [decimate] > 1 reads
    the COG overviews instead of full resolution."""
    with rasterio.open(href) as src:
        l, b, r, t = transform_bounds("EPSG:3857", src.crs, *bounds, densify_pts=8)
        sl, sb, sr, st = src.bounds
        if r <= sl or l >= sr or t <= sb or b >= st:
            return None
        pad = 60  # metres, so bilinear has neighbours at the edge
        win = from_bounds(
            max(l - pad, sl), max(b - pad, sb), min(r + pad, sr), min(t + pad, st),
            src.transform,
        ).round_offsets().round_lengths()
        if win.width < 2 or win.height < 2:
            return None
        oh = max(2, int(win.height / decimate))
        ow = max(2, int(win.width / decimate))
        data = src.read(1, window=win, out_shape=(oh, ow), resampling=resampling)
        tr = src.window_transform(win) * rasterio.Affine.scale(
            win.width / ow, win.height / oh
        )
        out = np.zeros(shape, dtype=dtype)
        dst_tr = rasterio.transform.from_bounds(*bounds, shape[1], shape[0])
        reproject(
            data, out,
            src_transform=tr, src_crs=src.crs, src_nodata=0,
            dst_transform=dst_tr, dst_crs="EPSG:3857", dst_nodata=0,
            resampling=resampling,
        )
        return out


def stretch(refl):
    return (np.clip(refl / 1.15, 0, 1) ** 0.6 * 255 + 0.5).astype(np.uint8)


def cloud_score(scl, green, swir):
    """0 for a clear pixel, higher the more it looks like cloud."""
    ndsi = (green - swir) / np.maximum(green + swir, 1e-3)
    # Bright in SWIR: the brighter, the cloudier (snow stays under ~0.15).
    score = np.clip((swir - 0.12) * 200, 0, 50).astype(np.float32)
    # Sen2Cor's cloud classes (and shadow) count as cloud whatever the
    # probability says.
    score[np.isin(scl, NOT_CLEAR)] += 100
    # Bright but bright in SWIR too: cloud, not snow (snow is dark there).
    score[(green > 0.25) & (ndsi < 0.35)] += 60
    return score


def survey(bounds, scenes, lonlat, n):
    """Coarse look ([n] x [n]) at every pass over the block.

    Returns the usual green reflectance of the clear passes per pixel
    (75th percentile: a pass much darker than this is under a cloud
    shadow) and, per scene id, (share of the block with data, clear share
    of that)."""
    looks = []
    for s in scenes:
        w, so, e, no = s["bbox"]
        if e < lonlat[0] or w > lonlat[2] or no < lonlat[1] or so > lonlat[3]:
            continue
        try:
            scl = read_into(s["scl"], bounds, (n, n), Resampling.nearest, np.uint8, 2)
            if scl is None:
                continue
            g, sw = (
                read_into(s[k], bounds, (n, n), Resampling.average, np.uint16, 4)
                .astype(np.float32) * 0.0001 + s["offset"]
                for k in ("green", "swir16")
            )
        except rasterio.errors.RasterioIOError:
            continue
        valid = scl != 0
        looks.append((s["id"], valid, g, valid & (cloud_score(scl, g, sw) < CLEAR)))
    if not looks:
        return np.full((n, n), np.nan, np.float32), {}
    stack = np.stack([np.where(c, g, np.nan) for _, _, g, c in looks])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.nanpercentile(stack, 75, axis=0).astype(np.float32)
    shares = {}
    for sid, valid, g, c in looks:
        clear = c & ~((ref > 0.3) & (g < ref * SHADOW))
        nv = int(valid.sum())
        shares[sid] = (nv / valid.size, clear.sum() / nv if nv else 0.0)
    return ref, shares


def order_for_block(scenes, shares):
    """Passes in the order they fill the block: first the newest recent
    ones that cover most of it almost cloud-free (one clean picture instead
    of a patchwork of days), then the other recent ones, clearest first,
    then the older ones (only where the recent ones were all cloudy),
    clearest first."""
    good, rest, old = [], [], []
    for s in scenes:
        if s["id"] not in shares:
            continue
        cover, clear = shares[s["id"]]
        if not s.get("recent", True):
            old.append(s)
        elif cover > 0.3 and clear >= GOOD:
            good.append(s)
        else:
            rest.append(s)
    rest.sort(key=lambda s: -shares[s["id"]][1])
    old.sort(key=lambda s: -shares[s["id"]][1])
    return good + rest + old  # [scenes] is newest first already


def render_block(bx, by, scenes, zmax):
    """RGBA uint8 array of z11 block (bx, by) at zoom [zmax] resolution,
    the dates of the passes it used and the clear share."""
    n = 256 << (zmax - BLOCK_ZOOM)
    shape = (n, n)
    bounds = tile_bounds(BLOCK_ZOOM, bx, by)
    lonlat = transform_bounds("EPSG:3857", "EPSG:4326", *bounds)
    rgb = np.zeros((3, n, n), np.float32)
    best = np.full(shape, np.inf, np.float32)  # cloud score of the pixel kept
    used = set()
    lo = n // REF_SCALE
    ref, shares = survey(bounds, scenes, lonlat, lo)
    scenes = order_for_block(scenes, shares)
    # Smooth upsampling, so no blocks show where the reference changes.
    ref = np.asarray(
        Image.fromarray(np.nan_to_num(ref), "F").resize((n, n), Image.BILINEAR)
    )
    for s in scenes:
        w, so, e, no = s["bbox"]
        if e < lonlat[0] or w > lonlat[2] or no < lonlat[1] or so > lonlat[3]:
            continue
        if (best < CLEAR).all():
            break
        try:
            scl = read_into(s["scl"], bounds, shape, Resampling.nearest, np.uint8)
            if scl is None:
                continue
            valid = scl != 0
            # In block order: a later pass only wins if it is clearer by a
            # margin, so the base picture is kept where it is clear.
            if not (valid & (best >= CLEAR)).any():
                continue
            refl = {}
            for k in ("red", "green", "blue", "swir16"):
                b = read_into(s[k], bounds, shape, Resampling.bilinear, np.uint16)
                refl[k] = b.astype(np.float32) * 0.0001 + s["offset"]
        except (rasterio.errors.RasterioIOError, KeyError) as ex:
            log("skip", s["id"], ex)
            continue
        score = cloud_score(scl, refl["green"], refl["swir16"])
        # Cloud shadow: far darker than the same place on clear days.
        score[(ref > 0.3) & (refl["green"] < ref * SHADOW)] += 40
        # Cloud edges are thin and slip through: a ring round every cloud.
        cloudy = Image.fromarray(((score >= CLEAR) * 255).astype(np.uint8))
        ring = np.asarray(cloudy.filter(ImageFilter.MaxFilter(CLOUD_RING))) > 0
        score[ring] = np.maximum(score[ring], CLEAR + MARGIN)
        take = valid & (best >= CLEAR) & (score + MARGIN < best)
        if not take.any():
            continue
        for i, k in enumerate(("red", "green", "blue")):
            rgb[i][take] = refl[k][take]
        best[take] = score[take]
        used.add(s["time"][:10])
    out = np.zeros((n, n, 4), np.uint8)
    for i in range(3):
        out[..., i] = stretch(rgb[i])
    out[..., 3] = np.where(np.isfinite(best), 255, 0)
    return out, used, float((best < CLEAR).mean())


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, "WEBP", quality=78, method=4)


def write_block(arr, bx, by, zmax, out):
    k = 1 << (zmax - BLOCK_ZOOM)
    for j in range(k):
        for i in range(k):
            a = arr[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256]
            if a[..., 3].max() == 0:
                continue
            im = Image.fromarray(a, "RGBA")
            if a[..., 3].min() == 255:
                im = im.convert("RGB")
            save(im, f"{out}/{zmax}/{bx * k + i}/{by * k + j}.webp")


def build_lower(out, zmax, zmin):
    for z in range(zmax - 1, zmin - 1, -1):
        parents = set()
        zdir = f"{out}/{z + 1}"
        for xs in os.listdir(zdir):
            for f in os.listdir(f"{zdir}/{xs}"):
                parents.add((int(xs) // 2, int(f.split(".")[0]) // 2))
        for px, py in parents:
            canvas = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
            for dy in (0, 1):
                for dx in (0, 1):
                    p = f"{zdir}/{px * 2 + dx}/{py * 2 + dy}.webp"
                    if os.path.exists(p):
                        canvas.paste(Image.open(p).convert("RGBA"), (dx * 256, dy * 256))
            im = canvas.resize((256, 256), Image.LANCZOS)
            if im.getextrema()[3][0] == 255:
                im = im.convert("RGB")
            save(im, f"{out}/{z}/{px}/{py}.webp")
        log("zoom", z, len(parents))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bbox", type=float, nargs=4, default=DEFAULT_BBOX)
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument(
        "--fill-days",
        type=int,
        default=40,
        help="older passes, back to this many days, fill what stayed cloudy",
    )
    ap.add_argument("--zmax", type=int, default=14)
    ap.add_argument("--zmin", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--today", help="YYYY-MM-DD, default today (UTC)")
    a = ap.parse_args()
    today = (
        dt.date.fromisoformat(a.today) if a.today else dt.datetime.now(dt.timezone.utc).date()
    )
    scenes = search(a.bbox, max(a.days, a.fill_days), today)
    since = (today - dt.timedelta(days=a.days)).isoformat()
    for s in scenes:
        s["recent"] = s["time"][:10] >= since
    log(len(scenes), "scenes", sum(s["recent"] for s in scenes), "recent")
    x0, y0, x1, y1 = tile_range(a.bbox, BLOCK_ZOOM)
    blocks = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    used = set()
    clear_sum = 0.0

    def job(b):
        arr, u, c = render_block(b[0], b[1], scenes, a.zmax)
        write_block(arr, b[0], b[1], a.zmax, a.out)
        return b, u, c

    with ThreadPoolExecutor(a.workers) as ex:
        for i, (b, u, c) in enumerate(ex.map(job, blocks)):
            used |= u
            clear_sum += c
            log(f"block {i + 1}/{len(blocks)} {b} clear {c:.0%} days {sorted(u)}")
    build_lower(a.out, a.zmax, a.zmin)
    meta = {
        "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
        "from": (today - dt.timedelta(days=a.days)).isoformat(),
        "to": today.isoformat(),
        "fillFrom": (today - dt.timedelta(days=a.fill_days)).isoformat(),
        "days": sorted(used, reverse=True),
        "clear": round(clear_sum / max(1, len(blocks)), 3),
        "minzoom": a.zmin,
        "maxzoom": a.zmax,
        "bbox": list(a.bbox),
        "source": "Copernicus Sentinel-2 L2A (Earth Search, AWS)",
    }
    with open(f"{a.out}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    log(json.dumps(meta))


if __name__ == "__main__":
    main()
