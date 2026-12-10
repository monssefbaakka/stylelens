"""Reproduce the comparison between visual ranking and type-aware ranking."""
import csv
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from stylelens.embeddings import extract, load_embedding_model
from rank_reference import measure

def main():
    data = ROOT / "ml/data/visual-demo"
    with (data / "catalogue.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    gallery = [r for r in rows if r["split"] == "gallery"]
    blind = [r for r in rows if r["split"] == "blind"]
    if len(blind) != 72:
        raise SystemExit("Download the full split first: python demo/prepare.py (without --demo-only).")
    torch.set_num_threads(3)
    model, _ = load_embedding_model("stylelens_visual_v1")
    v = extract(model, [data / r["image_path"] for r in gallery + blind], batch_size=16, device="cpu")
    scores = v[len(gallery):] @ v[:len(gallery)].T
    params = json.loads((ROOT / "demo/resultats-classement.json").read_text())["params"]
    print(json.dumps({"baseline": measure(blind, gallery, scores),
                      "type_aware": measure(blind, gallery, scores, params)}, indent=2))

if __name__ == "__main__":
    main()
