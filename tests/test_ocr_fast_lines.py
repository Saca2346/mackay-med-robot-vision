"""SizeTextReader(fast_lines=True): text lines cut without the text-detection model, recogniser only.
The line cutter is tested on drawn labels; the reader tests need RapidOCR >= 2 and its models (skipped otherwise)."""
import cv2
import numpy as np
import pytest

from src.box_ocr import cut_lines


def _label(lines, h=140, w=480, dark_frame=0):
    img = np.full((h + 2 * dark_frame, w + 2 * dark_frame, 3), 60 if dark_frame else 245, np.uint8)
    img[dark_frame:dark_frame + h, dark_frame:dark_frame + w] = 245
    y = dark_frame + 50
    for text in lines:
        cv2.putText(img, text, (dark_frame + 15, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3, cv2.LINE_AA)
        y += 60
    return img


def test_cut_lines_two_lines():
    lines = cut_lines(_label(["angiolite", "2.5 x 29 mm"]))
    assert len(lines) == 2
    (a, qa), (b, qb) = lines
    assert qa[:, 1].mean() < qb[:, 1].mean()                     # top line first
    assert a.shape[1] < b.shape[1]                               # "angiolite" is shorter than "2.5 x 29 mm"


def test_cut_lines_ignores_dark_frame_beside_the_spine():
    lines = cut_lines(_label(["angiolite", "2.5 x 29 mm"], dark_frame=25))
    assert len(lines) == 2
    for img, _ in lines:
        assert img.shape[0] < 80                                 # a line, not the whole framed crop


def test_cut_lines_blank_crop():
    assert cut_lines(np.full((60, 200, 3), 245, np.uint8)) == []


@pytest.fixture(scope="module")
def readers():
    pytest.importorskip("rapidocr")
    from src.box_ocr import SizeTextReader
    try:
        fast, normal = SizeTextReader(threads=1, fast_lines=True), SizeTextReader(threads=1)
    except Exception as e:                                       # models not available offline
        pytest.skip(f"RapidOCR not usable: {e}")
    if fast._api != 2:
        pytest.skip("fast_lines needs rapidocr >= 2")
    return fast, normal


def _ident(tokens):
    from src.box_verifier import parse_identity
    return parse_identity(tokens, ["angiolite", "accuforce"])


@pytest.mark.parametrize("flip", [False, True])
def test_fast_read_same_identity_as_normal_read(readers, flip):
    fast, normal = readers
    img = _label(["angiolite", "2.5 x 29 mm"])
    if flip:
        img = cv2.rotate(img, cv2.ROTATE_180)                    # upside-down spine
    a, b = _ident(fast.read(img).tokens), _ident(normal.read(img).tokens)
    assert (a.product, a.diameter, a.length) == ("angiolite", 2.5, 29.0)
    assert (a.product, a.diameter, a.length) == (b.product, b.diameter, b.length)


def test_fast_read_tokens_carry_geometry(readers):
    fast, _ = readers
    res = fast.read(_label(["angiolite", "2.5 x 29 mm"]))
    assert res.tokens and all(t.poly is not None and t.poly.shape == (4, 2) for t in res.tokens)


def test_small_crop_skips_the_fast_path(readers, monkeypatch):
    fast, _ = readers
    called = []
    monkeypatch.setattr(fast, "_read_lines", lambda crop: called.append(1))
    fast.read(cv2.resize(_label(["angiolite", "2.5 x 29 mm"]), (110, 32)))
    assert not called                                            # below fast_min_side: the normal reader only


def test_unclear_fast_read_falls_back(readers, monkeypatch):
    fast, _ = readers
    monkeypatch.setattr(fast, "_read_lines", lambda crop: None)  # fast path says "not clear"
    a = _ident(fast.read(_label(["angiolite", "2.5 x 29 mm"])).tokens)
    assert (a.diameter, a.length) == (2.5, 29.0)                 # the normal read still answers
