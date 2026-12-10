"""Index the real gallery via the live StyleLens encoder and PostgreSQL."""
from __future__ import annotations
import argparse, csv, json, math, os, subprocess, uuid
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

def upload(base, file):
    boundary = uuid.uuid4().hex
    prefix = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
              f"filename=\"{file.name}\"\r\nContent-Type: image/jpeg\r\n\r\n").encode()
    body = prefix + file.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = Request(base + "/embed", data=body,
                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)

def literal(x):
    return "'" + str(x).replace("'", "''") + "'"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Override the prepared catalogue directory")
    p.add_argument("--inference", default="http://127.0.0.1:18000")
    p.add_argument("--psql", help="Native psql path; otherwise use the demo Docker Compose project")
    p.add_argument("--top1", action="store_true", help="Use the dedicated DINOv2 Compose project")
    p.add_argument("--only-first", type=int, help="Limit gallery size for a quick smoke test")
    p.add_argument("--expanded", action="store_true", help="Use the independent larger DINOv2 catalogue")
    args = p.parse_args()
    if args.expanded and args.top1:
        p.error("Choose --top1 or --expanded, not both")
    data = args.data or ROOT / ("ml/data/visual-expanded" if args.expanded else "ml/data/visual-demo")
    with (data/"catalogue.csv").open(encoding="utf-8", newline="") as f:
        gallery = [r for r in csv.DictReader(f) if r["split"] == "gallery"]
    if args.only_first is not None:
        gallery = gallery[:args.only_first]
    if not gallery:
        raise ValueError("The gallery is empty.")
    with urlopen(args.inference+"/health", timeout=10) as response:
        model = json.load(response)
    expected = "stylelens_dino_v2" if args.top1 or args.expanded else "stylelens_visual_v1"
    if model["model"] != expected:
        raise ValueError("Start the optimized model before populating the demo database.")
    sql = ["CREATE TEMP TABLE new_gallery (LIKE products INCLUDING DEFAULTS);"]
    for i,item in enumerate(gallery,1):
        obj = upload(args.inference,data/item["image_path"])
        vec = obj["embedding"]
        if obj["model"] != model["model"] or len(vec) != model["dim"] or not all(map(math.isfinite,vec)):
            raise ValueError("Unexpected encoder response.")
        values = [str(int(item["id"])),*(literal(item[k]) for k in (
            "productDisplayName","gender","masterCategory","subCategory","articleType","baseColour","image_path")),
            "'gallery'",literal(json.dumps(vec,separators=(",",":")))+"::vector"]
        sql.append("INSERT INTO new_gallery(id,name,gender,master_category,sub_category,article_type,base_colour,image_path,split,embedding) VALUES ("+",".join(values)+");")
        if i%20 == 0 or i==len(gallery):
            print(f"Encoded {i}/{len(gallery)} products",flush=True)
    # Demo DB is isolated; upserts avoid deleting unrelated records. Detect a mixed profile before writes.
    sql.extend([f"SELECT 1 / CASE WHEN EXISTS (SELECT 1 FROM catalog_meta WHERE key='model' AND value <> '{expected}') THEN 0 ELSE 1 END;",
                "INSERT INTO products SELECT * FROM new_gallery ON CONFLICT (id) DO UPDATE SET embedding=excluded.embedding;",
                f"INSERT INTO catalog_meta(key,value) VALUES ('model','{expected}'),('fine_tuned','false') ON CONFLICT (key) DO UPDATE SET value=excluded.value;"])
    if args.psql:
        cmd = [args.psql,"-h","127.0.0.1","-p","15432","-U","stylelens","-d","stylelens"]
    else:
        profile = "expanded" if args.expanded else "top1" if args.top1 else "optimized"
        cmd = ["docker","compose","--env-file",f".env.{profile}","-p",f"stylelens-{profile}",
               "exec","-T","postgres","psql","-U","stylelens","-d","stylelens"]
    subprocess.run(cmd+["-q","-v","ON_ERROR_STOP=1","-1"],cwd=ROOT,input="\n".join(sql),encoding="utf-8",env={**os.environ,"PGCLIENTENCODING":"UTF8"},check=True)
    print(f"Loaded {len(gallery)} real products with {model['dim']} dimensions.")

if __name__ == "__main__":
    main()
