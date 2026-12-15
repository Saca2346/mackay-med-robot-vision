"""Size rules of the AI PC rescue read v2 (aipc/tasks/rescue_read.py, 14 Dec 2026): which reads may give a size.
Each case is a real misread found by the check against the boxes' true identity (rescue_eval4.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aipc", "tasks"))
rr = pytest.importorskip("rescue_read")


def test_along_needs_two_agreeing_variants():
    assert rr._agreed([20.0]) == set()                 # box20 K09: one variant read the across "2.0" as "20"
    assert rr._agreed([12.0, 12.0, 12.0, 12.0]) == {12.0}
    assert len(rr._agreed([20.0, 9.0])) == 2           # two values = not read


def test_strong_band_first_then_along_then_weak():
    assert rr._pick({24.0}, set(), {19.0}) == {24.0}
    assert rr._pick(set(), {15.0}, {5.0}) == {15.0}    # close K19: weak "5mm" loses to the along tiles' 15
    assert rr._pick(set(), set(), {19.0}) == {19.0}    # Task 2 Chroma "2.519": weak, nothing else read
    assert len(rr._pick({55.0}, {15.0}, set())) == 2   # band and along disagree = not read


def test_dropped_decimal_point_is_not_a_length():
    assert rr._sizes(set(), {3.0}, set(), {30.0}, {15.0}, set()) == ({3.0}, {15.0})    # Sapphire 3 x 15, close set
    assert rr._sizes({3.0}, set(), set(), {24.0}, {30.0}, set()) == ({3.0}, {24.0})    # K18, along read "3.0" as 30
    D, L = rr._sizes({2.0}, set(), set(), set(), {20.0, 9.0}, set())                  # box20 K09: stays ambiguous
    assert D == {2.0} and len(L) == 2


def test_diameter_not_a_quarter_is_dropped():
    D, L = rr._sizes(set(), set(), {3.53}, set(), set(), {36.0})      # Chroma 3.5 x 36 turned 180: "3.53" misread
    assert D == set() and L == {36.0}
    D, _ = rr._sizes({2.75}, set(), set(), set(), set(), set())
    assert D == {2.75}
