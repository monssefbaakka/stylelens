"""Fetch reproducible real photos; no third-party photos bundled."""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]

DATASET = "hgjun/fashion-product-images-small"

def download(url):
    for n in range(3):
        try:
            with urlopen(url, timeout=28) as response:
                return response.read()
        except OSError:
            if n == 2:
                raise
            time.sleep(1 + n)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, help="Existing Kaggle images/ directory, if available")
    parser.add_argument("--demo-only", action="store_true", help="Fetch the gallery and the demonstration photos only")
    parser.add_argument("--parquet", type=Path, help="Read the Hugging Face Parquet shard instead of individual images")
    parser.add_argument("--bulk", action="store_true", help="Download the public Parquet shard once (about 138 MB)")
    parser.add_argument("--expanded", action="store_true", help="Use the larger DINOv2 catalogue")
    args = parser.parse_args()
    target = ROOT / ("ml/data/visual-expanded" if args.expanded else "ml/data/visual-demo")
    if sum([args.images_dir is not None, args.parquet is not None, args.bulk]) > 1:
        parser.error("Choose one of --images-dir, --parquet or --bulk.")
    if args.bulk or args.parquet:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            parser.error("The Parquet options require pyarrow: python -m pip install pyarrow")
    if args.bulk:
        target.mkdir(parents=True, exist_ok=True)
        args.parquet = target / "source.parquet"
        if not args.parquet.is_file():
            url = "https://huggingface.co/datasets/hgjun/fashion-product-images-small/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
            temp = args.parquet.with_suffix(".partial")
            with urlopen(url, timeout=90) as source, temp.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            temp.replace(args.parquet)
    manifest = ROOT / "demo/catalogue.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if args.demo_only:
        records = [r for r in records if r["split"] == "gallery" or r["id"] in
                   {"27284", "17411", "34651", "5606", "8103", "40621"}]
    if args.expanded:
        with (ROOT / "demo/expanded-gallery.csv").open(encoding="utf-8", newline="") as stream:
            records.extend(csv.DictReader(stream))
    photos = {}
    raw_by_id = {}
    if args.parquet:
        wanted = {r["id"] for r in records}
        for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=1000, columns=["id", "image"]):
            for row in batch.to_pylist():
                key = str(row["id"])
                if key in wanted:
                    raw_by_id[key] = row["image"]["bytes"]
            if len(raw_by_id) == len(wanted):
                break
    if not args.images_dir:
        def verified(r):
            path = target / r["image_path"]
            return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        # Dataset Viewer thumbnails and original Parquet files may have different JPEG encodings.
        # Use the exact benchmark bytes for both sources, rather than silently changing inputs.
        def parquet_matches(r):
            raw = raw_by_id.get(r["id"])
            return raw is not None and hashlib.sha256(raw).hexdigest() == r["sha256"]
        missing = [r for r in records if not verified(r) and not parquet_matches(r)]
        for offset in sorted({int(r["source_row"]) // 100 * 100 for r in missing}):
            query = urlencode(dict(dataset=DATASET, config="default", split="train", offset=offset, length=100))
            rows = json.loads(download("https://datasets-server.huggingface.co/rows?" + query))
            for record in rows["rows"]:
                row = record["row"]
                photos[str(row["id"])] = row["image"]["src"]
    (target / "images").mkdir(parents=True, exist_ok=True)
    def fetch(r):
        out = target / r["image_path"]
        if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == r["sha256"]:
            return
        if args.images_dir:
            raw = (args.images_dir / (r["id"] + ".jpg")).read_bytes()
        elif parquet_matches(r):
            raw = raw_by_id[r["id"]]
        else:
            raw = download(photos[r["id"]])
        if hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError(f"Image {r['id']}: source changed; expected the exact evaluation photo.")
        out.write_bytes(raw)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, _ in enumerate(pool.map(fetch, records), 1):
            if i % 25 == 0 or i == len(records):
                print(f"{i}/{len(records)} validated", flush=True)
    with (target / "catalogue.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"Ready: {target}")

if __name__ == "__main__":
    main()
