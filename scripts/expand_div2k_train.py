#!/usr/bin/env python3
"""Download DIV2K_train_HR.zip (800 2K photos) and extract capped PNGs into data/sota_corpus/train."""
from __future__ import annotations

import io
import shutil
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image

URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
CACHE = Path("data/downloads_cache/DIV2K_train_HR.zip")
OUT = Path("data/sota_corpus/train")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not (CACHE.exists() and CACHE.stat().st_size > 3_000_000_000):
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".part")
        print(f"Downloading {URL} -> {CACHE} ...", flush=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (Shardelix-V4-Research)"})
        downloaded = 0
        next_report = 250 * 1024 * 1024
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(2 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    print(f"  Downloaded {downloaded / 1024 / 1024:.0f} MiB ...", flush=True)
                    next_report += 250 * 1024 * 1024
        tmp.replace(CACHE)
        print(f"Download complete: {CACHE.stat().st_size / 1024 / 1024:.1f} MiB", flush=True)

    print("Extracting & capping to max-side 768px PNGs for fast RAM-cached training ...", flush=True)
    added = 0
    with zipfile.ZipFile(CACHE) as z:
        pngs = sorted(n for n in z.namelist() if n.lower().endswith(".png") and "__macosx" not in n.lower())
        for idx, name in enumerate(pngs, 1):
            dest = OUT / f"div2k_tr_{Path(name).stem}.png"
            if dest.exists():
                continue
            with Image.open(io.BytesIO(z.read(name))) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) > 768:
                    sc = 768.0 / float(max(w, h))
                    im = im.resize((max(64, int(round(w * sc))), max(64, int(round(h * sc)))), Image.Resampling.BICUBIC)
                im.save(dest, format="PNG")
            added += 1
            if idx % 200 == 0:
                print(f"  Extracted {idx}/{len(pngs)}", flush=True)
    print(f"DONE | added={added} | total train images={len(list(OUT.glob('*.png')))}", flush=True)


if __name__ == "__main__":
    main()
