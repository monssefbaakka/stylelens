"""Compare the two profiles on the released dedicated holdout."""
import csv
import json
import re
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'ml'),str(ROOT/'inference-service')]
from stylelens.embeddings import extract,load_embedding_model
from app.colour import dominant_colour
from rank_reference import group, choose, rank

DATA=ROOT/'ml/data/visual-demo'
p=ROOT/'catalog-api/src/main/java/com/stylelens/catalog/search/ColourFamilies.java'
palette={label:family for family,x in re.findall(r'Map.entry\("([^"]+)", List.of\(([^)]+)\)',p.read_text(encoding='utf-8')) for label in re.findall(r'"([^"]+)"',x)}
def colour_family(label):
 return palette.get(label.strip().lower())

def evaluate(gallery,queries,scores,guesses):
 same=both=topfive=badshoe=0
 for q,s,guess in zip(queries,scores,guesses):
  shortlist=[(int(i),float(s[i]),gallery[i]) for i in np.argsort(-s,kind='stable')[:60]]
  if guess is None:
   ranked,_=rank(shortlist,(.64,.015,.01,.10,False),5)
  else:
   fam=choose(shortlist,group,.64,.015)
   eligible=[h for h in shortlist if fam is None or group(h[2])==fam]
   typ=choose(eligible,lambda x:x['articleType'],.64,.01)
   ranked=sorted(eligible,key=lambda h:(-(h[1]+.10*(h[2]['articleType']==typ)+.02*(colour_family(h[2]['baseColour'])==guess)),h[0]))[:5]
  first=ranked[0][2]
  same+=first['articleType']==q['articleType']
  both+=first['articleType']==q['articleType'] and first['baseColour']==q['baseColour']
  topfive+=sum(x['articleType']==q['articleType'] for _,_,x in ranked)
  badshoe+=group(q)=='Footwear/closed' and any(group(x)=='Footwear/open' for _,_,x in ranked)
 return dict(same_type_at_1=same,same_type_exact_colour_at_1=both,same_type_at_5=topfive,closed_shoe_queries_returning_open_footwear=badshoe)

def main():
 with (DATA/'catalogue.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
 g=[r for r in rows if r['split']=='gallery'];q=[r for r in rows if r['split']=='top1_fresh']
 if len(q)!=96:
  raise SystemExit("Download the entire evaluation set: python demo/prepare.py --bulk (without --demo-only).")
 assert not {r['id'] for r in g}&{r['id'] for r in q}
 torch.set_num_threads(4)
 guesses=[]
 for r in q:
  with Image.open(DATA/r['image_path']) as image:guesses.append(dominant_colour(image))
 out={}
 for profile,size,c in [('stylelens_visual_v1',224,[None]*len(q)),('stylelens_dino_v2',168,guesses)]:
  net,_=load_embedding_model(profile)
  z=extract(net,[DATA/r['image_path'] for r in g+q],image_size=size,device='cpu',batch_size=20)
  out[profile]=evaluate(g,q,z[len(g):]@z[:len(g)].T,c)
 print(json.dumps({'gallery':len(g),'queries':len(q),'results':out},indent=2))
if __name__=='__main__':main()
