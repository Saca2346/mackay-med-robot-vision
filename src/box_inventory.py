"""
Shelf inventory: EVERY physical box on the shelf is recorded with its identity (product, size, GTIN, LOT, expiry),
a picture of its spine, and who checked it. Used in three steps:

  1. scan     (before the day of the operation, no time pressure) - the camera sweeps the shelf; each box is read many
              times and its identity is only SET when >= 2 independent sources agree (the same rule as request
              verification: barcode = 2, size text = 1, REF = 1, GTIN text = 1) with no read contradicting.
              The result is a DRAFT; boxes whose identity cannot be set are marked "to be checked".
  2. check    a nurse checks every box (picture + data) and confirms / corrects it. Only entries checked by a person
              are used during the operation. When a list of the shelf's contents already exists (import), the scan
              result is matched to that list: missing / extra boxes show at once.
  3. operation (scripts/test_webcam_box.py --inventaris) - request "angiolite 2.5 x 29": the box to fetch is already
              known from the inventory (FEFO: earliest expiry first) and is searched on the shelf by the LOOK of its
              spine (colour per section), not by its old position, so a moved box is still found. That box is still
              verified again (barcode / text + REF) before PICK; the look only sets the reading order.
"""
from __future__ import annotations

import csv
import datetime as dt
import pathlib
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

from src.box_verifier import NO_SIZE, Evidence, Request, brand_of, combined_score, support

# ------------------------------------------------------------------ data
STATUS_DRAF = "draf"                  # draft: from the scan, not checked by a person yet
STATUS_CEK = "perlu_dicek"            # to be checked: the scan could not set the identity (too little / conflicting evidence)
STATUS_OK = "terverifikasi"           # verified: checked by a nurse, USED during the operation
STATUS_DAFTAR = "belum_dipetakan"     # not mapped: from the shelf contents list (import), not found on the shelf yet
STATUS_DIAMBIL = "diambil"            # taken: already taken by the robot (TERAMBIL) - not searched again
ACTIVE = (STATUS_OK,)


@dataclass
class InvBox:
    box_id: str                                   # K01, K02, ... (fixed number, unchanged when the box is moved)
    product: str = ""
    diameter: float | None = None
    length: float | None = None
    brand: str = ""
    gtin: str = ""
    lot: str = ""
    expiry: str = ""                              # YYYY-MM-DD
    status: str = STATUS_DRAF
    sources: str = ""                             # evidence during the scan, e.g. "barcode + teks + REF (5 bacaan)"
    order: int = 0                                # left -> right order in the scan (a hint, not a key)
    thumb: str = ""                               # spine picture (relative to the inventory folder)
    sig: str = ""                                 # ciri tampilan (angka dipisah spasi)
    pos: str = ""                                 # shelf map (rak_inventaris.py peta): "x y w" of the spine centre and
                                                  # width as fractions of the camera frame (target lock, box_lock.py)
    checked_by: str = ""
    checked_at: str = ""
    taken_at: str = ""
    note: str = ""

    def key(self):
        return self.product, self.diameter, self.length

    def label(self) -> str:
        size = "" if self.diameter is None else f" {self.diameter:g} x {self.length:g} mm"
        return f"{self.product}{size}" if self.product else "(belum diketahui)"

    def expiry_date(self) -> dt.date | None:
        try:
            return dt.date.fromisoformat(self.expiry) if self.expiry else None
        except ValueError:
            return None

    def signature(self) -> np.ndarray | None:
        return np.array([float(v) for v in self.sig.split()], dtype=np.float32) if self.sig else None


class Inventory:
    """data/rak/inventaris.csv + data/rak/punggung/<box_id>.jpg."""

    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self.dir = self.path.parent
        self.boxes: dict[str, InvBox] = {}
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    b = InvBox(**{k.name: r.get(k.name, "") for k in fields(InvBox)})
                    b.diameter = float(b.diameter) if b.diameter not in ("", None) else None
                    b.length = float(b.length) if b.length not in ("", None) else None
                    b.order = int(b.order or 0)
                    self.boxes[b.box_id] = b

    def reload(self) -> None:
        """Read again from the file. The test program holds the inventory while it runs; without this a
        `rak_inventaris kembali` run in another window is overwritten by the old copy when the next TERAMBIL is saved."""
        self.boxes = Inventory(self.path).boxes

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[k.name for k in fields(InvBox)])
            w.writeheader()
            for b in sorted(self.boxes.values(), key=lambda b: b.box_id):
                row = asdict(b)
                row["diameter"] = "" if b.diameter is None else f"{b.diameter:g}"
                row["length"] = "" if b.length is None else f"{b.length:g}"
                w.writerow(row)
        tmp.replace(self.path)

    def new_id(self) -> str:
        n = max([int(k[1:]) for k in self.boxes if k[1:].isdigit()] + [0]) + 1
        return f"K{n:02d}"

    def thumb_path(self, b: InvBox) -> pathlib.Path:
        return self.dir / b.thumb

    def candidates(self, req: Request, today: dt.date | None = None) -> list[InvBox]:
        """VERIFIED boxes matching the request, in FEFO order (earliest expiry first; no date last).
        Expired boxes are left out."""
        today = today or dt.date.today()
        want = getattr(req, "expiry", None)            # request for one specific box among identical ones
        out = [b for b in self.boxes.values() if b.status in ACTIVE and b.product == req.product
               and (req.diameter is None or (b.diameter is not None and abs(b.diameter - req.diameter) < 1e-6
                                             and b.length is not None and abs(b.length - req.length) < 1e-6))
               and (want is None or b.expiry_date() == want)
               and not (b.expiry_date() and b.expiry_date() < today)]
        return sorted(out, key=lambda b: (b.expiry_date() is None, b.expiry_date() or dt.date.max, b.box_id))

    def counts(self) -> dict:
        c: dict = {}
        for b in self.boxes.values():
            c[b.status] = c.get(b.status, 0) + 1
        return c


# ------------------------------------------------------------------ identity from several reads (no request)
def candidate_keys(ev: Evidence, catalog=None) -> set:
    """Identities (product, diameter, length) PROPOSED by one read: a complete size text, a REF, or a GTIN in the
    verified catalogue."""
    keys = set()
    t = ev.text
    if t is not None and t.product_ok:
        if t.product in NO_SIZE:
            keys.add((t.product, None, None))            # product without a size (Sled Bag): the name alone = complete text
        elif t.diameter_ok and t.length_ok:
            keys.add((t.product, t.diameter, t.length))
    for r in ev.refs:
        keys.add((r.product, r.diameter, r.length))
    for c in ev.codes:
        e = catalog.get(c.gtin) if catalog is not None else None
        if e is not None and e.verified:
            keys.add((e.product, e.diameter_mm, e.length_mm))
    return keys


def pieced_keys(evs: list) -> set:
    """Identities assembled from text FRAGMENTS of several reads (product from one read, diameter / length from
    another). A wrong combination drops out by itself in identify(): a read with other numbers = a contradiction."""
    prods, dias, lens = set(), set(), set()
    for e in evs:
        t = e.text
        if t is None:
            continue
        if t.product_ok and t.product in NO_SIZE:
            continue                                     # already a whole identity in candidate_keys
        if t.product_ok and t.product:
            prods.add(t.product)
        if t.diameter_ok and t.diameter is not None:
            dias.add(t.diameter)
        if t.length_ok and t.length is not None:
            lens.add(t.length)
    return {(p, d, ln) for p in prods for d in dias for ln in lens} if len(prods) == 1 else set()


def identify(evs: list, catalog=None, need: int = 2, today: dt.date | None = None) -> tuple:
    """The reads of ONE box (number not in doubt) -> (identity | None, sources, note).
    CERTAIN when: >= `need` reads contribute matching evidence, combined score >= 2 (barcode 2 / size text 1 /
    REF 1 / GTIN text 1), a single GTIN, NO read contradicts, and no other identity also qualifies. When nothing is
    certain: a PROPOSAL (sources start with "USULAN") when exactly one identity has a complete size text from
    >= `need` reads without contradiction - for a nurse to check carefully, never used before it is checked."""
    evs = [e for e in evs if not e.too_far]
    keys = set().union(*[candidate_keys(e, catalog) for e in evs]) if evs else set()
    keys |= pieced_keys(evs)
    if not keys:
        return None, "", "belum ada bacaan yang lengkap" if evs else "belum terbaca"
    ok, weak, notes = [], [], []
    for key in sorted(keys, key=str):
        req = Request(*key)
        sups = [support(e, req, catalog, today=today) for e in evs]
        if any(c for _, c in sups):
            notes.append(f"{_fmt(key)}: ada bacaan yang bertentangan")
            continue
        contrib = [a for a, _ in sups if a]
        if len(contrib) < need:
            notes.append(f"{_fmt(key)}: baru {len(contrib)} bacaan")
            continue
        atoms = frozenset().union(*contrib)
        score, gtins = combined_score(atoms)
        if len(gtins) > 1:
            notes.append(f"{_fmt(key)}: dua GTIN")
            continue
        if score >= 2:
            ok.append((key, _sources(atoms), len(contrib)))
        elif score == 1:
            weak.append((key, _sources(atoms), len(contrib)))
            notes.append(f"{_fmt(key)}: baru 1 bukti")
    if len(ok) == 1:
        key, src, n = ok[0]
        return key, f"{src} ({n} bacaan)", ""
    if len(ok) > 1:
        return None, "", "dua identitas berbeda: " + ", ".join(_fmt(k) for k, _, _ in ok)
    if len(weak) == 1:
        key, src, n = weak[0]
        return key, f"USULAN 1 bukti: {src} ({n} bacaan) - cek teliti", ""
    return None, "", "; ".join(notes)


def codes_for(evs: list, key, catalog=None) -> tuple[str, str, str]:
    """GTIN / LOT / expiry from a barcode matching the identity `key` -> (gtin, lot, 'YYYY-MM-DD')."""
    for e in reversed(evs):
        for c in e.codes:
            ent = catalog.get(c.gtin) if catalog is not None else None
            if ent is not None and (ent.product, ent.diameter_mm, ent.length_mm) == tuple(key):
                return c.gtin, c.lot or "", c.expiry.isoformat() if c.expiry else ""
    return "", "", ""


def _fmt(key) -> str:
    p, d, l = key
    return p if d is None else f"{p} {d:g}x{l:g}"


def _sources(atoms) -> str:
    names = [n for n, ok in (("barcode", any(isinstance(a, tuple) and a[0] == "bc" for a in atoms)),
                             ("teks GTIN", any(isinstance(a, tuple) and a[0] == "gt" for a in atoms)),
                             ("teks", {"tp", "td", "tl"} <= atoms), ("REF", "ref" in atoms)) if ok]
    return " + ".join(names)


# ------------------------------------------------------------------ ciri tampilan punggung
SIG_PARTS = 6          # the spine is split into 6 parts lengthwise; each part: a colour histogram
_H_BINS, _S_BINS, _V_BINS = 12, 3, 3


def spine_crop(frame: np.ndarray, poly) -> np.ndarray:
    """The box spine from the frame, straightened and made HORIZONTAL (long side = image width)."""
    from src.box_geometry import warp_upright
    img = warp_upright(frame, poly, min_side=16, pad=0.0)
    if img.shape[0] > img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def signature(crop: np.ndarray) -> np.ndarray:
    """Spine look signature: colour histogram (HSV) of each lengthwise part, concatenated and normalised.
    Robust to position / size in the image; the part order follows the spine direction (compared both ways)."""
    img = cv2.resize(crop, (SIG_PARTS * 16, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    parts = []
    for k in range(SIG_PARTS):
        seg = hsv[:, k * 16:(k + 1) * 16].reshape(-1, 3).astype(np.float32)
        h, s, v = seg[:, 0], seg[:, 1], seg[:, 2]
        colored = s > 60
        hh = np.histogram(h[colored], bins=_H_BINS, range=(0, 180))[0].astype(np.float32)
        ss = np.histogram(s, bins=_S_BINS, range=(0, 256))[0].astype(np.float32)
        vv = np.histogram(v, bins=_V_BINS, range=(0, 256))[0].astype(np.float32)
        part = np.concatenate([hh * 1.5, ss * 0.5, vv * 0.5])
        parts.append(part / max(float(np.linalg.norm(part)), 1e-6))
    return np.concatenate(parts)


def similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Similarity of two signatures (0..1), compared both ways (a box can be placed upside down)."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    n = len(a) // SIG_PARTS
    rev = np.concatenate([b[k * n:(k + 1) * n] for k in reversed(range(SIG_PARTS))])
    return max(float(np.dot(a, b)), float(np.dot(a, rev))) / SIG_PARTS


def sig_str(sig: np.ndarray) -> str:
    return " ".join(f"{v:.4f}" for v in sig)


# ------------------------------------------------------------------ an existing list of the shelf's contents
def import_list(inv: Inventory, rows: list[dict]) -> int:
    """List of the shelf's contents (product, diameter, length, quantity [, gtin, lot, expiry]) -> 'belum_dipetakan'
    entries. During the scan, boxes whose identity is set are matched to these entries."""
    n = 0
    for r in rows:
        prod = (r.get("produk") or r.get("product") or "").strip().lower()
        if not prod:
            continue
        d = r.get("diameter", "").strip()
        ln = (r.get("panjang") or r.get("length") or "").strip()
        qty = int((r.get("jumlah") or r.get("qty") or "1").strip() or 1)
        for _ in range(qty):
            b = InvBox(box_id=inv.new_id(), product=prod, diameter=float(d.replace(",", ".")) if d else None,
                       length=float(ln.replace(",", ".")) if ln else None, brand=brand_of(prod),
                       gtin=(r.get("gtin") or "").strip(), lot=(r.get("lot") or "").strip(),
                       expiry=(r.get("kedaluwarsa") or r.get("expiry") or "").strip(), status=STATUS_DAFTAR,
                       note="dari daftar isi rak")
            inv.boxes[b.box_id] = b
            n += 1
    return n


def place_scanned(inv: Inventory, key, sources: str, gtin: str, lot: str, expiry: str, order: int,
                  thumb: str, sig: str) -> InvBox:
    """A scanned box whose identity is set -> inventory entry. When a 'belum_dipetakan' list entry has the same
    identity (and the same LOT when both have one), that entry is used: it is now mapped. Otherwise a new draft
    entry (a box not on the list)."""
    p, d, l = key
    match = [b for b in inv.boxes.values() if b.status == STATUS_DAFTAR and b.key() == (p, d, l)
             and not (b.lot and lot and b.lot != lot)]
    b = min(match, key=lambda b: (not (b.lot and b.lot == lot), b.box_id)) if match else None
    if b is None:
        b = InvBox(box_id=inv.new_id(), product=p, diameter=d, length=l, brand=brand_of(p),
                   note="tidak ada di daftar isi rak" if any(x.note == "dari daftar isi rak"
                                                               for x in inv.boxes.values()) else "")
        inv.boxes[b.box_id] = b
    b.status = STATUS_DRAF
    b.sources, b.order, b.thumb, b.sig = sources, order, thumb, sig
    b.gtin, b.lot, b.expiry = gtin or b.gtin, lot or b.lot, expiry or b.expiry
    return b
