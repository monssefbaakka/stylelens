"""Compare the original and expanded DINOv2 catalogues on the independent 800-photo holdout."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from benchmark_extended import ROOT, bootstrap, csv_rows, get_palette, hits, outcome, prepare_photos
from stylelens.embeddings import extract, load_embedding_model
from app.colour import dominant_colour


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--holdout-parquet", required=True, type=Path)
    cli.add_argument("--gallery-root", type=Path, default=ROOT / "ml/data/visual-expanded")
    cli.add_argument("--holdout-root", type=Path, default=ROOT / "ml/data/expanded-holdout")
    cli.add_argument("--results", type=Path, default=ROOT / "ml/data/expanded-results.json")
    opts = cli.parse_args()
    baseline = csv_rows(ROOT / "demo/catalogue.csv")
    additions = csv_rows(ROOT / "demo/expanded-gallery.csv")
    holdout = csv_rows(ROOT / "demo/expanded-holdout.csv")
    previous = csv_rows(ROOT / "demo/extended-holdout.csv")
    full = baseline + additions
    for field in ("id", "group", "sha256"):
        if {r[field] for r in holdout} & {r[field] for r in full + previous}:
            raise ValueError(f"Holdout overlaps the catalogue or previous test by {field}")
        if len({r[field] for r in holdout}) != len(holdout):
            raise ValueError(f"Holdout duplicates {field}")
    gallery = [r for r in full if r["split"] == "gallery"]
    original_size = sum(r["split"] == "gallery" for r in baseline)
    prepare_photos(holdout, opts.holdout_parquet, opts.holdout_root)

    def paths(rows, root):
        for row in rows:
            path = root / row["image_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image differs from manifest: {row['id']}")
            yield path

    gallery_paths = list(paths(gallery, opts.gallery_root))
    queries = list(paths(holdout, opts.holdout_root))
    palette = get_palette()
    families = []
    for path in queries:
        with Image.open(path) as im:
            families.append(dominant_colour(im))
    torch.set_num_threads(5)
    model, _ = load_embedding_model("stylelens_dino_v2")
    kwargs = dict(image_size=168, device="cpu", batch_size=20)
    gv = extract(model, gallery_paths, **kwargs)
    qv = extract(model, queries, **kwargs)
    similarity = qv @ gv.T
    compared = {}
    for label, pool, matrix in (
        ("current", gallery[:original_size], similarity[:, :original_size]),
        ("expanded", gallery, similarity),
    ):
        compared[label] = np.array([
            outcome(row, hits(scores, pool, guessed, palette))
            for row, scores, guessed in zip(holdout, matrix, families)
        ])
    labels = ("type_at_1", "type_and_colour_at_1", "type_hits_at_5",
              "closed_shoe_queries", "closed_queries_with_open_in_top5")
    def summarize(matrix):
        return dict(zip(labels, matrix.sum(axis=0).astype(int).tolist()))
    result = {
        "gallery_size": {"current": original_size, "expanded": len(gallery)},
        "holdout": len(holdout),
        "counts_by_type": dict(Counter(r["articleType"] for r in holdout)),
        "totals": {key: summarize(value) for key, value in compared.items()},
        "per_type": {t: {
            k: summarize(v[[i for i, r in enumerate(holdout) if r["articleType"] == t]])
            for k, v in compared.items()
        } for t in sorted({r["articleType"] for r in holdout})},
        "delta_pp_95": {labels[i]: bootstrap(compared["expanded"][:, i] - compared["current"][:, i])
                        for i in range(2)},
    }
    opts.results.parent.mkdir(parents=True, exist_ok=True)
    opts.results.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["totals"], indent=2))


if __name__ == "__main__":
    main()
