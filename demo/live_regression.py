"""Run deployed API contracts, with optional parity for 60 benchmark queries."""
import argparse,io,json
from pathlib import Path

import requests
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api",default="http://127.0.0.1:18080")
    p.add_argument("--demo-images",type=Path,default=ROOT/"ml/data/visual-demo/images")
    p.add_argument("--holdout-root",type=Path,default=ROOT/"ml/data/extended-holdout")
    p.add_argument("--cases",type=Path)
    p.add_argument("--results",type=Path)
    a=p.parse_args()
    s=requests.Session()
    s.trust_env=False
    cases_done=[]
    def send(raw,params=None,typ="image/jpeg",expected=200):
        resp=s.post(a.api+"/api/search",params=params or {},
                   files={"image":("test.jpg",raw,typ)},timeout=20)
        assert resp.status_code==expected, (resp.status_code,resp.text[:500])
        return resp.json()
    def ok(name,valid):
        assert valid,name
        cases_done.append(name)
        print("PASS",name,flush=True)
    info=s.get(a.api+"/api/info",timeout=8).json()
    ok('deployed model and catalogue',info['catalog']['products']==986 and info['inference']['model']=='stylelens_dino_v2')
    shoe=(a.demo_images/"8103.jpg").read_bytes(); kurta=(a.demo_images/"40621.jpg").read_bytes()
    x=send(shoe,{'k':5})['results']
    ok('black trainer first, no sandals or flip-flops in its top 5',
       x[0]['articleType']=='Sports Shoes' and x[0]['baseColour']=='Black' and all(r['articleType'] not in ('Sandals','Flip Flops') for r in x))
    y=send(kurta,{'k':5})['results']
    ok('green kurta first',y[0]['articleType']=='Kurtas' and y[0]['baseColour']=='Green')
    z=send(shoe,{'colour':'auto','articleType':'Sports Shoes','gender':'Men'})
    ok('automatic colour, exact type and department combine',z['query']['colourFamily']=='black' and z['results']
       and all(r['baseColour'].lower() in ('black','charcoal') and r['gender']=='Men' and r['articleType']=='Sports Shoes' for r in z['results']))
    blue=send(shoe,{'colour':'blue','articleType':'Sports Shoes'})
    ok('manual correction overrides detected black',blue['query']['colourFamily']=='blue' and blue['results']
       and all(r['baseColour'].lower() in ('blue','navy blue','light blue','turquoise blue','teal') for r in blue['results']))
    white=io.BytesIO();Image.new("RGB",(64,64),"white").save(white,format="JPEG")
    blank=send(white.getvalue(),{'colour':'auto'})
    ok('uncertain colour asks instead of silently returning unfiltered results',blank['query']['needsColour'] and not blank['results'])
    empty=send(shoe,{'category':'Accessories','articleType':'Sports Shoes','colour':'black'})
    ok('conflicting filters return empty instead of broadening',empty['results']==[] and not empty['query']['needsColour'])
    similar=s.get(a.api+f"/api/products/{x[0]['id']}/similar",params={'colour':'auto'},timeout=10).json()
    ok('similar products exclude the reference and keep its known colour',
       similar['query']['colourFamily']=='black' and similar['results'] and
       all(r['id']!=x[0]['id'] and r['baseColour'].lower() in ('black','charcoal') for r in similar['results']))
    invalid=send(shoe,{'colour':'imaginary'},expected=400)
    ok('invalid colour is a validation error',bool(invalid.get('detail')))
    corrupt=send(b'not a real jpeg',expected=400)
    ok('damaged JPEG is rejected',bool(corrupt.get('detail')))
    media=send(b'GIF89a',typ="image/gif",expected=415)
    ok('unsupported media type is rejected',bool(media.get('detail')))
    parity=0;mismatches=[];n=0
    if a.cases:
        inputs=json.loads(a.cases.read_text(encoding='utf-8'))
        for i,case in enumerate(inputs,1):
            q=case['query']
            result=send((a.holdout_root/q['image_path']).read_bytes(),{'k':5})['results']
            ids=[str(r['id']) for r in result]
            expected=case['expected_top5']
            parity+=ids==expected
            n+=1
            if ids!=expected:
                mismatches.append({'query':q['id'],'api':ids,'exact_reference':expected})
            if i%12==0:print(f"API parity {i}/{len(inputs)} checked",flush=True)
    data={'functional_api_pass':len(cases_done),'cases':cases_done,
          'api_parity_cases':n,'exact_top5_matches':parity,'mismatches':mismatches}
    if a.results:a.results.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(data),flush=True)

if __name__=='__main__':main()
