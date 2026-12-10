"""Estimate a coarse colour family from pixels, without changing search embeddings."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def dominant_colour(image: Image.Image) -> str | None:
    im=image.convert("RGB")
    im.thumbnail((140,140))
    h,s,v=np.moveaxis(np.asarray(im.convert("HSV"),dtype=np.float32)/255,2,0)
    light_boundary=(s<.13)&(v>.87)
    mask=Image.fromarray(np.pad(light_boundary.astype(np.uint8),1,constant_values=1)).copy()
    ImageDraw.floodfill(mask,(0,0),2)
    fg=np.asarray(mask)[1:-1,1:-1]!=2
    if float(fg.mean())<.045:
        return None

    palette=np.full(h.shape,"purple",dtype="<U7")
    palette[(h<.045)|(h>=.94)]="red"
    palette[(h>=.045)&(h<.11)]="orange"
    palette[(h>=.11)&(h<.185)]="yellow"
    palette[(h>=.185)&(h<.455)]="green"
    palette[(h>=.455)&(h<.72)]="blue"
    palette[(h>=.825)&(h<.94)]="pink"
    warm=(h>=.025)&(h<.17)
    palette[warm&(v<.63)&(s>=.22)]="brown"
    palette[warm&(v>=.58)&(s>=.12)&(s<.40)]="beige"
    pale=s<.17
    palette[pale&(v>=.77)]="white"
    palette[pale&(v<.77)]="grey"
    palette[(v<.22)&~((h>=.47)&(h<.72)&(s>.30)&(v>.15))]="black"

    # The centre generally contains the article rather than the backdrop.
    y,x=np.mgrid[0:im.height,0:im.width]
    weights=fg*(.16+.84*np.exp(-((x/im.width-.5)/.25)**2-((y/im.height-.49)/.30)**2))
    values=sorted(((float(weights[palette==c].sum()),c) for c in np.unique(palette)),reverse=True)
    total=float(weights.sum())
    best,colour=values[0]
    second=values[1][0] if len(values)>1 else 0.0
    return colour if best/total>=.43 and (best-second)/total>=.12 else None
