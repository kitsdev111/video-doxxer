import numpy as np
from videodoxxer.data.dem import decode_terrarium_rgb, latlon_to_tile


def test_decode_terrarium_rgb():
    # Sea level = 0 m -> R=128, G=0, B=0 -> 128*256 - 32768 = 0
    rgb = np.array([[[128, 0, 0], [128, 100, 0]]], dtype=np.uint8)
    elev = decode_terrarium_rgb(rgb)
    assert np.allclose(elev, [0.0, 100.0])


def test_latlon_to_tile():
    x, y = latlon_to_tile(0.0, 0.0, zoom=1)
    assert (x, y) == (1, 1)
    x2, y2 = latlon_to_tile(47.4979, 19.0402, zoom=11)
    assert 0 <= x2 < 2048
    assert 0 <= y2 < 2048
