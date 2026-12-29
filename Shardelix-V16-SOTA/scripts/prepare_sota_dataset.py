#!/usr/bin/env python3
"""Build a leak-free, multi-domain SOTA training & validation corpus for Shardelix-Hybrid.

Domains included (strictly separated from all holdout benchmarks):
  1. DIV2K_valid_HR (100 high-resolution natural images, downscaled to max-side 1280 for fast RAM caching)
  2. Official DAFNE fresco artworks (16 archives from vision.unipv.it, strictly excluding #24 Resurrection)
  3. Shardelix_Benchmark_Dataset DEVELOPMENT split ONLY:
     - Even-numbered Cho MIT 2010 (cho_02, 04, ..., 20) — odd cho_01..19 stay untouched holdout
     - Even-numbered LSU DocDataset (doc0, doc2, ..., doc58) — odd doc1..59 & real1..3 stay untouched holdout
     - Independent synthetic textures/lineart (excluding any Cho/LSU recuts)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile
from PIL import Image

DIV2K_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
# 16 diverse medium-resolution DAFNE frescoes (strictly excluding #24 Piero della Francesca Resurrection)
DAFNE_IDS = [0, 1, 2, 4, 6, 11, 12, 13, 14, 15, 16, 18, 19, 26, 27, 28]


def _save_capped_png(im: Image.Image, dest: Path, max_side: int = 1280) -> None:
    im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.BICUBIC)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG")


def _download_bytes(url: str, cache_path: Path) -> Path:
    if cache_path.exists() and cache_path.stat().st_size > 10_000:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Shardelix-Research)"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(cache_path)
    return cache_path


def extract_benchmark_dev(bm_root: Path, train_dir: Path, val_dir: Path) -> tuple[int, int]:
    tr = va = 0
    if not bm_root.exists():
        print(f"[WARN] Benchmark dataset not found at {bm_root}", flush=True)
        return tr, va

    # 1. Even-numbered Cho MIT 2010 (10 images: 8 train, 2 val)
    cho_gt = bm_root / "ground_truth" / "01_Cho_MIT_2010"
    if cho_gt.exists():
        even_cho = []
        for zp in sorted(cho_gt.glob("cho_*_432.zip")):
            m = re.match(r"cho_(\d+)_432", zp.stem)
            if m and int(m.group(1)) % 2 == 0:
                even_cho.append(zp)
        for idx, zp in enumerate(even_cho):
            with zipfile.ZipFile(zp) as z:
                if "source.png" in z.namelist():
                    im = Image.open(io.BytesIO(z.read("source.png")))
                    target = val_dir if idx >= len(even_cho) - 2 else train_dir
                    _save_capped_png(im, target / f"cho_dev_{zp.stem}.png")
                    if target is val_dir:
                        va += 1
                    else:
                        tr += 1

    # 2. Even-numbered LSU DocDataset unique documents (doc0, doc2, ..., doc58 -> 30 docs: 26 train, 4 val)
    lsu_gt = bm_root / "ground_truth" / "02_LSU_DocDataset"
    if lsu_gt.exists():
        seen_docs = {}
        for zp in sorted(lsu_gt.glob("doc*_*.zip")):
            m = re.match(r"doc(\d+)_", zp.stem)
            if m:
                doc_num = int(m.group(1))
                if doc_num % 2 == 0 and doc_num not in seen_docs:
                    seen_docs[doc_num] = zp
        doc_keys = sorted(seen_docs)
        for idx, doc_num in enumerate(doc_keys):
            zp = seen_docs[doc_num]
            with zipfile.ZipFile(zp) as z:
                ref_names = [n for n in z.namelist() if n.endswith("reference.png") or n.endswith("source.png")]
                if ref_names:
                    im = Image.open(io.BytesIO(z.read(ref_names[0])))
                    target = val_dir if idx >= len(doc_keys) - 4 else train_dir
                    _save_capped_png(im, target / f"lsu_dev_doc{doc_num:02d}.png")
                    if target is val_dir:
                        va += 1
                    else:
                        tr += 1

    # 3. Independent synthetic textures (unique source hashes, non-Cho)
    syn_gt = bm_root / "ground_truth" / "06_Synthetic"
    if syn_gt.exists():
        seen_sizes = set()
        for zp in sorted(syn_gt.glob("*_64_none_*.zip")):
            with zipfile.ZipFile(zp) as z:
                if "source.png" in z.namelist():
                    raw = z.read("source.png")
                    sig = (len(raw), raw[:64])
                    if sig not in seen_sizes:
                        seen_sizes.add(sig)
                        im = Image.open(io.BytesIO(raw))
                        _save_capped_png(im, train_dir / f"syn_{zp.stem}.png")
                        tr += 1
    return tr, va


def download_and_extract_dafne(catalog_path: Path, cache_dir: Path, train_dir: Path, val_dir: Path) -> tuple[int, int]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    by_id = {int(a["id"]): a for a in cat["archives"]}
    selected = []
    for aid in DAFNE_IDS:
        a = by_id.get(aid)
        if not a:
            continue
        if "resurrez" in a["url"].lower() or "resurrect" in a["name"].lower():
            continue
        if a["width"] * a["height"] <= 6_000_000:
            selected.append(a)

    print(f"Downloading {len(selected)} official DAFNE fresco archives in parallel...", flush=True)
    downloaded: list[tuple[dict, Path]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(_download_bytes, a["url"], cache_dir / f"dafne_{a['id']:02d}_{a['url'].rsplit('/',1)[-1]}"): a
            for a in selected
        }
        for fut in as_completed(futs):
            a = futs[fut]
            try:
                zp = fut.result()
                downloaded.append((a, zp))
                print(f"  [DAFNE OK] #{a['id']:02d} {a['name']} ({zp.stat().st_size // 1024 // 1024} MiB)", flush=True)
            except Exception as e:
                print(f"  [DAFNE SKIP] #{a['id']:02d} {a['name']}: {e}", flush=True)

    downloaded.sort(key=lambda x: x[0]["id"])
    tr = va = 0
    for idx, (a, zp) in enumerate(downloaded):
        try:
            with zipfile.ZipFile(zp) as z:
                refs = [
                    n for n in z.namelist()
                    if n.lower().endswith((".jpg", ".jpeg", ".png"))
                    and "/frag_eroded/" not in n
                    and "__macosx" not in n.lower()
                    and len(n.strip("/").split("/")) <= 2
                ]
                if not refs:
                    continue
                im = Image.open(io.BytesIO(z.read(refs[0])))
                target = val_dir if idx >= max(1, len(downloaded) - 3) else train_dir
                _save_capped_png(im, target / f"dafne_{a['id']:02d}.png", max_side=1400)
                if target is val_dir:
                    va += 1
                else:
                    tr += 1
        except Exception as e:
            print(f"  [DAFNE EXTRACT ERR] #{a['id']:02d}: {e}", flush=True)
    return tr, va


def download_and_extract_div2k(cache_dir: Path, train_dir: Path, val_dir: Path) -> tuple[int, int]:
    print("Downloading DIV2K_valid_HR.zip (100 2K natural images)...", flush=True)
    tr = va = 0
    try:
        zp = _download_bytes(DIV2K_URL, cache_dir / "DIV2K_valid_HR.zip")
        print(f"  [DIV2K OK] {zp.stat().st_size // 1024 // 1024} MiB — extracting...", flush=True)
        with zipfile.ZipFile(zp) as z:
            pngs = sorted(n for n in z.namelist() if n.lower().endswith(".png") and "__macosx" not in n.lower())
            for idx, name in enumerate(pngs):
                im = Image.open(io.BytesIO(z.read(name)))
                target = val_dir if idx >= len(pngs) - 12 else train_dir
                _save_capped_png(im, target / f"div2k_{Path(name).stem}.png", max_side=1024)
                if target is val_dir:
                    va += 1
                else:
                    tr += 1
    except Exception as e:
        print(f"  [DIV2K SKIP] {e}", flush=True)
    return tr, va


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-root", type=Path, default=Path(r"C:\Users\vomin\Downloads\Shardelix_Benchmark_Dataset"))
    p.add_argument("--out-dir", type=Path, default=Path("data/sota_corpus"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/downloads_cache"))
    args = p.parse_args()

    train_dir = args.out_dir / "train"
    val_dir = args.out_dir / "val"
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Repo built-in examples
    for ex in sorted(Path("data/examples").glob("*.png")):
        _save_capped_png(Image.open(ex), train_dir / f"repo_{ex.name}")

    b_tr, b_va = extract_benchmark_dev(args.benchmark_root, train_dir, val_dir)
    print(f"Extracted Benchmark DEV split -> train={b_tr}, val={b_va}", flush=True)

    d_tr, d_va = download_and_extract_dafne(Path("reports/dafne_official_catalog.json"), args.cache_dir, train_dir, val_dir)
    print(f"Extracted Official DAFNE frescoes -> train={d_tr}, val={d_va}", flush=True)

    v_tr, v_va = download_and_extract_div2k(args.cache_dir, train_dir, val_dir)
    print(f"Extracted DIV2K 2K natural photos -> train={v_tr}, val={v_va}", flush=True)

    tot_tr = len(list(train_dir.glob("*.png")))
    tot_va = len(list(val_dir.glob("*.png")))
    print(f"DONE SOTA CORPUS | train={tot_tr} images | val={tot_va} images | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
