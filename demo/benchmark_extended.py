"""Re-run the independent, 600-photo StyleLens comparison."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'ml'),str(ROOT/'inference-service')]
from stylelens.embeddings import extract,load_embedding_model
from app.colour import dominant_colour
from rank_reference import group, choose, rank

def csv_rows(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def prepare_photos(manifest, parquet, asset_root):
    if parquet is None:
        return
    import pyarrow.parquet as pq
    refs={r['id']:r for r in manifest}
    remaining=set(refs)
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=750,columns=['id','image']):
        for raw in batch.to_pylist():
            key=str(raw['id'])
            if key not in remaining:
                continue
            data=raw['image']['bytes']
            row=refs[key]
            if not data or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError(f"Unexpected input for product {key}")
            p=asset_root/row['image_path']
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(data)
            remaining.remove(key)
        if not remaining:
            break
    if remaining:
        raise ValueError("Wrong dataset shard or missing photographs")

def get_palette():
    src=(ROOT/'catalog-api/src/main/java/com/stylelens/catalog/search/ColourFamilies.java').read_text(encoding='utf-8')
    return {label: cf for cf,ls in re.findall(r'Map.entry\("([^"]+)", List.of\(([^)]+)\)',src)
            for label in re.findall(r'"([^"]+)"',ls)}

def hits(s, gallery, guess, palette):
    shortlist=[(int(i),float(s[i]),gallery[i]) for i in np.argsort(-s,kind='stable')[:60]]
    if guess is None:
        return [h[2] for h in rank(shortlist,(.64,.015,.01,.10,False),5)[0]]
    fam=choose(shortlist,group,.64,.015)
    eligible=[h for h in shortlist if fam is None or group(h[2])==fam]
    typ=choose(eligible,lambda r:r['articleType'],.64,.01)
    def adjusted(h):
        return h[1]+.10*(h[2]['articleType']==typ)+.02*(palette.get(h[2]['baseColour'].strip().lower())==guess)
    eligible.sort(key=lambda h:(-adjusted(h),h[0]))
    return [h[2] for h in eligible[:5]]

def outcome(row, items):
    relevant=[i['articleType']==row['articleType'] for i in items]
    relevant_colour=bool(relevant and relevant[0] and items[0]['baseColour']==row['baseColour'])
    closed=group(row)=='Footwear/closed'
    sandals=closed and any(group(x)=='Footwear/open' for x in items)
    return [int(bool(relevant and relevant[0])),int(relevant_colour),sum(relevant),int(closed),int(sandals)]

def bootstrap(delta):
    rng=np.random.default_rng(37921)
    samples=delta[rng.integers(0,len(delta),size=(6000,len(delta)))].mean(axis=1)
    return [round(float(x)*100,2) for x in np.quantile(samples,[.025,.975])]

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gallery-root',type=Path,default=ROOT/'ml/data/visual-demo')
    cli.add_argument('--holdout-root',type=Path,default=ROOT/'ml/data/extended-holdout')
    cli.add_argument('--holdout-manifest',type=Path,default=ROOT/'demo/extended-holdout.csv')
    cli.add_argument('--holdout-parquet',type=Path)
    cli.add_argument('--results',type=Path,default=ROOT/'demo/extended-results.json')
    cli.add_argument('--gallery-cache',type=Path,help='Optional directory of previously checked gallery vectors')
    cli.add_argument('--requests',type=Path,help='Save 60 stratified search cases for live API parity check')
    args=cli.parse_args()
    gallery=[r for r in csv_rows(ROOT/'demo/catalogue.csv') if r['split']=='gallery']
    queries=csv_rows(args.holdout_manifest)
    all_previous=csv_rows(ROOT/'demo/catalogue.csv')
    for attr in ('id','group','sha256'):
        assert not {r[attr] for r in all_previous}&{r[attr] for r in queries}
        assert len({q[attr] for q in queries})==len(queries)
    prepare_photos(queries,args.holdout_parquet,args.holdout_root)
    qpaths=[args.holdout_root/r['image_path'] for r in queries]
    for r,path in zip(queries,qpaths):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError(f"Invalid holdout input {r['id']}")
    palette=get_palette()
    guesses=[]
    for path in qpaths:
        with Image.open(path) as im:guesses.append(dominant_colour(im))
    torch.set_num_threads(5)
    scores={}; top={}; seconds={}
    for label,profile,size,col in (('previous','stylelens_visual_v1',224,[None]*len(queries)),('current','stylelens_dino_v2',168,guesses)):
        m,_=load_embedding_model(profile)
        gpaths=[args.gallery_root/r['image_path'] for r in gallery]
        cache=args.gallery_cache/f'{label}.npy' if args.gallery_cache else None
        if cache is not None and cache.exists(): G=np.load(cache)
        else: G=extract(m,gpaths,image_size=size,device='cpu',batch_size=20)
        if len(G)!=len(gallery):raise ValueError('The gallery vectors do not match the manifest')
        start=time.perf_counter()
        Q=extract(m,qpaths,image_size=size,device='cpu',batch_size=20)
        seconds[label]=round(time.perf_counter()-start,2)
        M=Q@G.T
        top[label]=[hits(s,gallery,c,palette) for s,c in zip(M,col)]
        scores[label]=np.array([outcome(q,a) for q,a in zip(queries,top[label])])
        print(label,scores[label].sum(0).tolist(),'in',seconds[label],'seconds',flush=True)
    def counts(matrix):
        total=matrix.sum(axis=0)
        return dict(queries=len(matrix),same_type_at_1=int(total[0]),same_type_colour_at_1=int(total[1]),
                    same_type_in_top5=int(total[2]),closed_shoe_queries=int(total[3]),closed_queries_with_open_in_top5=int(total[4]))
    by_type={}
    picks=defaultdict(list)
    for idx,q in enumerate(queries): picks[q['articleType']].append(idx)
    for name,index in picks.items():by_type[name]={label:counts(s[index]) for label,s in scores.items()}
    data={'gallery':len(gallery),'query_count':len(queries),'counts':{k:counts(a) for k,a in scores.items()},
          'per_type':by_type,'cpu_batch_embedding_seconds':seconds,
          'delta_pp_95_percent_paired_bootstrap':{
          'same_type_at_1':bootstrap(scores['current'][:,0]-scores['previous'][:,0]),
          'same_type_and_colour_at_1':bootstrap(scores['current'][:,1]-scores['previous'][:,1]),
          }}
    args.results.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    if args.requests:
        cases=[{'query':queries[i],'expected_top5':[x['id'] for x in top['current'][i]]}
               for indices in picks.values() for i in indices[:5]]
        args.requests.write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(data['counts']),flush=True)
if __name__=='__main__':main()
