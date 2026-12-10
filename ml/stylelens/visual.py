"""Image-only descriptors for visual retrieval, shared by offline and online modes."""
import numpy as np

COLOR_DIM = 32

def color_signature(image):
    """Soft hue histogram plus lightness bins; square root for Hellinger similarity."""
    im=image.convert("RGB")
    im.thumbnail((192,192))
    hsv=np.asarray(im.convert("HSV"),dtype=np.float32)/255
    h,s,v=np.moveaxis(hsv,2,0)
    yy,xx=np.mgrid[0:im.height,0:im.width]
    xc=(xx+.5)/im.width; yc=(yy+.5)/im.height
    pos=.23+.77*np.exp(-((xc-.5)/.27)**2-((yc-.46)/.33)**2)
    w=pos
    # Keep white/black/gray separate instead of treating low-saturation colours as red.
    sw=np.clip((s-.06)/.23,0,1)*np.clip((v-.06)/.17,0,1)
    hue=h*12; k=hue.astype(int)%12; f=hue-np.floor(hue)
    # Distinguish light from dark colours without hard thresholds.
    lights=np.clip((v-.33)/.45,0,1)
    hist=np.zeros(COLOR_DIM,dtype=np.float32)
    for i,l in enumerate((1-lights,lights)):
        wt=w*sw*l
        hist[i*12:(i+1)*12]=np.bincount(k.ravel(),(wt*(1-f)).ravel(),12)+np.bincount(((k+1)%12).ravel(),(wt*f).ravel(),12)
    grey=v*7;g=np.clip(grey.astype(int),0,7);frac=grey-g
    hist[24:]=np.bincount(g.ravel(),(w*(1-sw)*(1-frac)).ravel(),8)+np.bincount(np.minimum(g+1,7).ravel(),(w*(1-sw)*frac).ravel(),8)
    return np.sqrt(hist/max(float(hist.sum()),1e-12)).astype(np.float32)

def fuse(components,weights):
    """Concatenate L2 unit blocks with sqrt weights (equivalent to weighted cosine)."""
    return np.concatenate([np.sqrt(w)*v for v,w in zip(components,weights) if w>0],axis=-1).astype(np.float32)
