from PIL import Image, ImageDraw
import pytest

from app.colour import dominant_colour

@pytest.mark.parametrize(("rgb","expected"), [
    ("#145fc4","blue"), ("#121417","black"), ("#ba131f","red"),
    ("#4b7630","green"), ("#794629","brown")])
def test_foreground_colour_is_not_white_backdrop(rgb,expected):
    image=Image.new("RGB",(80,80),"white")
    ImageDraw.Draw(image).rectangle((18,18,61,61),fill=rgb)
    assert dominant_colour(image)==expected

def test_blank_background_does_not_guess():
    assert dominant_colour(Image.new("RGB",(80,80),"white")) is None


def test_equal_red_and_blue_regions_require_manual_confirmation():
    image=Image.new("RGB",(100,100),"white")
    draw=ImageDraw.Draw(image)
    draw.rectangle((20,22,49,77),fill="#bc1722")
    draw.rectangle((50,22,79,77),fill="#175fc5")
    assert dominant_colour(image) is None


@pytest.mark.parametrize(("shape","xy"), [
    ((60,120),(12,33,47,85)), ((120,60),(34,12,86,47)), ((192,192),(43,60,149,131)),
])
def test_colour_is_stable_across_image_aspect_ratios(shape,xy):
    image=Image.new("RGB",shape,"#fbfbfb")
    ImageDraw.Draw(image).rectangle(xy,fill="#135da5")
    assert dominant_colour(image)=="blue"


def test_coloured_border_alone_does_not_override_central_product():
    image=Image.new("RGB",(96,96),"#b3221b")
    draw=ImageDraw.Draw(image)
    draw.rectangle((9,9,87,87),fill="white")
    draw.rectangle((24,21,71,74),fill="#206ab8")
    assert dominant_colour(image)=="blue"
