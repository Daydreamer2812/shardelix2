#!/usr/bin/env python3
"""Download 18 additional official DAFNE fresco masterpieces into data/sota_corpus/train.

Strictly excludes #24 (Piero della Francesca Resurrection) and all held-out
validation frescoes (#19, #26, #27, #28) so zero data leakage ever occurs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import zipfile
from PIL import Image

from scripts.prepare_sota_dataset import _download_bytes, _save_capped_png

EXTRA_DAFNE_IDS = [14, 18, 25, 29, 30, 31, 32, 33, 34, 35, 38, 40, 43, 45, 46, 48, 49, 50]
FORBIDDEN_VAL_OR_TEST = {19, 24, 26, 27, 28}


def main() -> None:
    cat = json.loads(Path("reports/dafne_official_catalog.json").read_text(encoding="utf-8"))
    by_id = {int(a["id"]): a for a in cat["archives"]}
    cache_dir = Path("data/downloads_cache")
    train_dir = Path("data/sota_corpus/train")
    train_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    for aid in EXTRA_DAFNE_IDS:
        if aid in FORBIDDEN_VAL_OR_TEST:
            continue
        a = by_id.get(aid)
        if not a:
            continue
        if "resurrez" in a["url"].lower() or "resurrect" in a["name"].lower():
            continue
        if a["width"] * a["height"] <= 5_500_000:
            selected.append(a)

    print(f"Downloading {len(selected)} additional DAFNE fresco masterpieces...", flush=True)
    added = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(_download_bytes, a["url"], cache_dir / f"dafne_{a['id']:02d}_{a['url'].rsplit('/',1)[-1]}"): a
            for a in selected
        }
        for fut in as_completed(futs):
            a = futs[fut]
            try:
                zp = fut.result()
                dest = train_dir / f"dafne_{a['id']:02d}.png"
                if not dest.exists():
                    with zipfile.ZipFile(zp) as z:
                        refs = [
                            n for n in z.namelist()
                            if n.lower().endswith((".jpg", ".jpeg", ".png"))
                            and "/frag_eroded/" not in n
                            and "__macosx" not in n.lower()
                            and len(n.strip("/").split("/")) <= 2
                        ]
                        if refs:
                            im = Image.open(io.BytesIO(z.read(refs[0])))
                            _save_capped_png(im, dest, max_side=1024)
                            added += 1
                print(f"  [OK] #{a['id']:02d} {a['name'][:48]} ({zp.stat().st_size // 1024 // 1024} MiB)", flush=True)
            except Exception as e:
                print(f"  [SKIP] #{a['id']:02d}: {e}", flush=True)

    tot = len(list(train_dir.glob("*.png")))
    tot_dafne = len(list(train_dir.glob("dafne_*.png")))
    print(f"DONE | added_dafne={added} | total_train_dafne={tot_dafne} | total_train_corpus={tot}", flush=True)


if __name__ == "__main__":
    main()
