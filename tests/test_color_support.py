import numpy as np
from app.color_support import crate_color


def test_color_is_local_to_detected_box_and_not_full_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:] = (0, 0, 220)
    image[30:70, 30:70] = (0, 220, 220)
    assert crate_color(image, (0.3, 0.3, 0.7, 0.7)) == "yellow"
    assert crate_color(image, (0, 0, 0.2, 0.2)) == "red"
    image[30:70, 30:70] = 20
    assert crate_color(image, (0.3, 0.3, 0.7, 0.7)) == "dark"


def test_tiny_or_neutral_crop_does_not_suggest_product():
    image = np.full((100, 100, 3), 150, dtype=np.uint8)
    assert crate_color(image, (0, 0, 1, 1)) is None
    assert crate_color(image, (0, 0, 0.05, 0.05)) is None
