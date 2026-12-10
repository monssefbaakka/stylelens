"""Reference source for type-aware ranking, tuned on development images only."""
import numpy as np
CLOSED=('Sports Shoes','Casual Shoes','Formal Shoes','Boots')
OPEN=('Sandals','Flip Flops')
def group(row):
 if row['masterCategory']!='Footwear': return row['masterCategory']
 if row['articleType'] in CLOSED: return 'Footwear/closed'
 if row['articleType'] in OPEN: return 'Footwear/open'
 return 'Footwear/other'
def choose(hits,key,minimum,margin):
 bins={}
 for j,s,r in hits:
  k=key(r)
  a=bins.setdefault(k,[])
  if len(a)<3:a.append(s)
 support=[]
 for k,a in bins.items():
  if len(a)<2:continue
  val=.55*a[0]+.30*a[1]+.15*a[-1]
  support.append((val,k))
 support.sort(key=lambda x:(-x[0],x[1]))
 if not support or support[0][0]<minimum:return
 if len(support)>1 and support[0][0]-support[1][0]<margin:return
 return support[0][1]
def rank(hits,params,limit=5):
 min_s,group_margin,type_margin,bonus,foot_only=params
 family=choose(hits,group,min_s,group_margin)
 restricted=family is not None and (not foot_only or family in ('Footwear/open','Footwear/closed'))
 eligible=[h for h in hits if not restricted or group(h[2])==family]
 typ=choose(eligible,lambda r:r['articleType'],min_s,type_margin)
 if typ is not None:
  eligible.sort(key=lambda h:(-(h[1]+bonus*(h[2]['articleType']==typ)),h[0]))
 return eligible[:limit],family if restricted else None
def measure(queries,gallery,score_rows,params=None,limit=5):
 from collections import Counter
 m=Counter()
 for q,scores in zip(queries,score_rows):
  hh=[(int(i),float(scores[i]),gallery[i]) for i in np.argsort(-scores,kind='stable')[:60]]
  ranked,family=(hh[:limit],None) if params is None else rank(hh,params,limit)
  m['queries']+=1
  m['returned']+=len(ranked); m['same_type_1']+=ranked[0][2]['articleType']==q['articleType']
  m['same_type_5']+=sum(r['articleType']==q['articleType'] for _,_,r in ranked)
  m['same_colour_type_1']+=ranked[0][2]['articleType']==q['articleType'] and ranked[0][2]['baseColour']==q['baseColour']
  f=group(q)
  if family:
   m['confident']+=1;m['confident_wrong']+=f!=family
  if f in ('Footwear/open','Footwear/closed'):
   other='Footwear/closed' if f=='Footwear/open' else 'Footwear/open'
   m['footwear']+=1
   m['opposite_5']+=sum(group(r)==other for _,_,r in ranked)
   m['footwear_correct_5']+=sum(group(r)==f for _,_,r in ranked)
   if f=='Footwear/closed':
    m['closed_queries']+=1;m['sandals_in_5']+=sum(group(r)==other for _,_,r in ranked)
    m['closed_any_sandals']+=any(group(r)==other for _,_,r in ranked)
 return dict(m)
