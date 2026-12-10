import numpy as np
from PIL import Image, ImageDraw

from stylelens.visual import color_signature, fuse

def test_blank_image_has_a_normalized_colour_signature():
    a=color_signature(Image.new("RGB",(32,20),"white"))
    assert a.shape==(32,)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(np.linalg.norm(a),1,atol=1e-6)

def test_colour_discriminates_identical_shapes_on_a_white_background():
    def make(colour):
        im=Image.new("RGB",(80,80),"white")
        ImageDraw.Draw(im).rectangle((20,15,60,65),fill=colour)
        return im
    red,blue=make("#a54232"),make("#2863aa")
    assert float(color_signature(red) @ color_signature(blue)) < .5

def test_fused_cosine_is_a_weighted_cosine():
    x=fuse([np.array([1.,0.]),np.array([1.,0.])],[.75,.25])
    y=fuse([np.array([0.,1.]),np.array([1.,0.])],[.75,.25])
    np.testing.assert_allclose(x @ y,.25,atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(x),1,atol=1e-6)
