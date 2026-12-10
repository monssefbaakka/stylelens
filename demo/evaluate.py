"""Blind holdout evaluator: the profile weights are frozen in the release code."""
import csv,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from stylelens.embeddings import load_embedding_model, extract
from stylelens.visual_profile import PROFILE_NAME,PROFILE
D=Path(__file__).resolve().parent
DATA=D.parent/'ml/data/visual-demo'
torch.set_num_threads(3)
def rows(path):
 with path.open() as f:return list(csv.DictReader(f))
all_rows=rows(DATA/'catalogue.csv')
orig=[r for r in all_rows if r['split']!='final']
gallery=[r for r in orig if r['split']=='gallery']
queries=[r for r in all_rows if r['split']=='final']
assert len(queries)>=48
assert not {r['group'] for r in orig}&{r['group'] for r in queries}
assert not {r['sha256'] for r in gallery}&{r['sha256'] for r in queries}
res={}
for label,model_name in [('baseline','mobilenet_v3_large'),('optimized',PROFILE_NAME)]:
 t=time.monotonic()
 model,_=load_embedding_model(model_name)
 E=extract(model,[DATA/r['image_path'] for r in gallery+queries],batch_size=16,device='cpu')
 norm=np.linalg.norm(E,axis=1)
 assert np.allclose(norm,1,atol=1e-5)
 gallery_v=E[:len(gallery)]; q=E[len(gallery):]
 rankings=np.argsort(-(q@gallery_v.T),axis=1,kind='stable')
 possible=np.array([[qr['articleType']==gr['articleType'] and qr['baseColour']==gr['baseColour'] for gr in gallery] for qr in queries])
 same=np.array([[qr['articleType']==gr['articleType'] for gr in gallery] for qr in queries])
 p=np.take_along_axis(possible,rankings[:,:5],axis=1)
 s=np.take_along_axis(same,rankings[:,:5],axis=1)
 eligible=possible.any(axis=1)
 res[label]={'article_type_precision_at_5':float(s.mean()),
             'article_type_top1':float(s[:,0].mean()),
             'exact_type_and_colour_precision_at_5':float(p[eligible].mean()),
             'exact_type_and_colour_top1':float(p[eligible,0].mean()),
             'colour_eligible_count':int(eligible.sum()),
             'embed_dimension':E.shape[1],
             'feature_seconds':round(time.monotonic()-t,1)}
out={'total_independent_queries':len(queries),'gallery_products':len(gallery),'profile':PROFILE,'scores':res}
print(json.dumps(out,indent=2))
