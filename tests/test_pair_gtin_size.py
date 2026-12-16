"""eval/pair_gtin_size.py: a GTIN that fails the GS1 check digit is a misread and is rejected, never paired or drafted."""
import csv
import importlib.util
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pair_gtin_size", REPO / "eval" / "pair_gtin_size.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def test_every_catalogue_gtin_passes_the_check_digit():
    rows = list(csv.DictReader(open(REPO / "data" / "gtin_catalog.csv", encoding="utf-8")))
    assert rows
    assert [r["gtin"] for r in rows if not P.gtin_ok(r["gtin"])] == []


def test_misreads_of_the_16_dec_desktop_run_fail():
    assert not P.gtin_ok("05413206912411")   # barcode decoded on the Nagomi 3 x 24 box (printed GTIN 05413206252428)
    assert not P.gtin_ok("00763000722858")
    assert P.gtin_ok("05413206252428")


def test_malformed_gtins_fail():
    for g in ("", None, "0541320625242", "054132062524280", "0541320625242X"):
        assert not P.gtin_ok(g)


def test_gs1_parse_marks_the_check():
    g = P.gs1("]C1(01)05413206252428(17)280131(10)260206")
    assert g["gtin"] == "05413206252428" and g["check_ok"] and g["d17"] == "280131" and g["ai10"] == "260206"
    assert P.gs1("0105413206912411" + P.GS + "17280131")["check_ok"] is False
    assert P.gs1("not a gs1 code") == {}


def test_method_check_uses_only_verified_catalogue_rows():
    rows = [{"gtin": "05413206252428", "verified": "1"}, {"gtin": "08714729831723", "verified": "0"},
            {"gtin": "08714729847267", "verified": ""}, {"gtin": "", "verified": "1"}]
    ver, draft = P.split_catalog(rows)
    assert set(ver) == {"05413206252428"}
    assert set(draft) == {"08714729831723", "08714729847267"}
    ver, draft = P.split_catalog(csv.DictReader(open(REPO / "data" / "gtin_catalog.csv", encoding="utf-8")))
    assert all(r["verified"] == "1" for r in ver.values()) and all(r["verified"] != "1" for r in draft.values())


def test_split_checked_keeps_good_rejects_bad_drops_non_gs1():
    found = [("(01)05413206252428(17)280131", 10, 20), ("(01)05413206912411(17)280131", 30, 40), ("HELLO", 50, 60)]
    good, bad = P.split_checked(found)
    assert [(g["gtin"], x, y) for g, x, y in good] == [("05413206252428", 10, 20)]
    assert [(g["gtin"], x, y) for g, x, y in bad] == [("05413206912411", 30, 40)]
