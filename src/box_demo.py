"""
Text request demo (meeting 5 Oct): the doctor's request (brand + product + spec) -> item in the inventory -> shelf
position / level -> message for the TM software. No camera.

The demo result is NEVER a "match": the text only says where the robot goes. The box is still verified by the camera
(test_webcam_box.py --inventaris ... --request ...) and the final confirmation stays with the doctor.

Status:
  SIAP      : verified stock + known position -> the robot may go to the position, then the camera verifies
  NO_POS    : stock exists, but its position is not in data/rak/posisi.csv -> a person must confirm
  EXPIRED   : stock exists, but all of it has expired -> never picked
  HABIS     : no stock (or all of it already taken)
  INVALID   : the request cannot be understood / is incomplete -> repeat the request
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
from dataclasses import dataclass, field

from src.box_inventory import ACTIVE, STATUS_DIAMBIL, InvBox, Inventory
from src.box_verifier import Request, brand_of, describe_request, parse_request

SIAP, NO_POS, EXPIRED, HABIS, INVALID = "ready_to_verify", "position_unknown", "expired", "out_of_stock", \
    "invalid_request"
TEKS_STATUS = {SIAP: "READY - robot goes to the position, then camera verification + doctor confirmation",
               NO_POS: "NEEDS CONFIRMATION - in stock, but the position is not in the position table",
               EXPIRED: "NOT PICKED - the stock is expired",
               HABIS: "NOT FOUND - out of stock",
               INVALID: "REPEAT - request not understood"}


# ------------------------------------------------------------------ tabel posisi
@dataclass
class Position:
    rak: str
    level: str
    kolom: str = ""
    sumber: str = ""                  # "contoh" = example, not from the team yet; never use it in the hospital
    seksi: str = ""                   # fixed section of the level (meeting 29-10, src/box_sections.py)

    def __str__(self) -> str:
        return (f"rack {self.rak}, level {self.level}" + (f", section {self.seksi}" if self.seksi else "")
                + (f", column {self.kolom}" if self.kolom else ""))


def load_positions(path: str | pathlib.Path) -> dict[str, Position]:
    """data/rak/posisi.csv: box_id,rak,level,kolom,sumber[,seksi] -> {box_id: Position}. Rows without rak/level
    are skipped."""
    path = pathlib.Path(path)
    out: dict[str, Position] = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bid, rak, level = (r.get(k, "").strip() for k in ("box_id", "rak", "level"))
            if bid and rak and level:
                rest = ((r.get(k) or "").strip() for k in ("kolom", "sumber", "seksi"))
                out[bid] = Position(rak, level, *rest)
    return out


def section_slot(box_id: str, positions: dict[str, Position], inv: Inventory) -> tuple[int | None, int]:
    """(place of the box in its section counted from the section's left end, boxes in that section) among the boxes
    still on the shelf: what the camera counts in one frame (src/box_sections.slot_in_view). A taken box leaves an
    empty place, so the slot is counted now, not stored. (None, 0) without a section or column; every box on the
    shelf has to be in the position table for the count to hold."""
    p = positions.get(box_id)
    if p is None or not p.seksi or not p.kolom.isdigit():
        return None, 0
    same = sorted((int(q.kolom), b) for b, q in positions.items()
                  if (q.rak, q.level, q.seksi) == (p.rak, p.level, p.seksi) and q.kolom.isdigit()
                  and not (b in inv.boxes and inv.boxes[b].status == STATUS_DIAMBIL))
    return [b for _, b in same].index(box_id) + 1, len(same)


# ------------------------------------------------------------------ one request
@dataclass
class LookupResult:
    text: str                                      # the request as given
    status: str
    request: Request | None = None
    box: InvBox | None = None
    position: Position | None = None
    reason: str = ""
    stock: list[str] = field(default_factory=list)  # every matching box_id (FEFO order)
    time: str = ""
    slot: int | None = None                        # place in its section among the boxes on the shelf (section_slot)
    section_boxes: int = 0


def pick_box(cands: list[InvBox], positions: dict[str, Position]) -> tuple[InvBox | None, str]:
    """The box sent to the robot from `cands` (already in FEFO order, not empty, none expired)
    -> (box, SIAP | NO_POS).
    Strict FEFO: always the first box. When its position is unknown -> NO_POS (a person decides); it does NOT move
    on to the next box with a known position, so a box that expires sooner is never skipped silently."""
    first = cands[0]
    return first, (SIAP if first.box_id in positions else NO_POS)


def lookup(text: str, inv: Inventory, positions: dict[str, Position], today: dt.date | None = None) -> LookupResult:
    today = today or dt.date.today()
    res = LookupResult(text=text, status=INVALID, time=dt.datetime.now().isoformat(timespec="seconds"))
    try:
        res.request = parse_request(text)
    except ValueError as e:
        res.reason = str(e)
        return res
    req = res.request
    cands = inv.candidates(req, today)
    res.stock = [b.box_id for b in cands]
    if not cands:
        same = [b for b in inv.boxes.values() if b.status in ACTIVE + (STATUS_DIAMBIL,)
                and Request(b.product, b.diameter, b.length, req.expiry and b.expiry_date()) == req]
        expired = [b for b in same if b.status in ACTIVE and b.expiry_date() and b.expiry_date() < today]
        taken = [b for b in same if b.status == STATUS_DIAMBIL]
        if expired:
            res.status = EXPIRED
            res.reason = "expired: " + ", ".join(f"{b.box_id} ({b.expiry})" for b in expired)
        else:
            res.status = HABIS
            res.reason = ("already taken: " + ", ".join(b.box_id for b in taken)) if taken else (
                f"no box with expiry {req.expiry.isoformat()} in the inventory" if req.expiry else "not in the inventory")
        return res
    res.box, res.status = pick_box(cands, positions)
    if res.box is not None:
        res.position = positions.get(res.box.box_id)
        res.slot, res.section_boxes = section_slot(res.box.box_id, positions, inv)
    if res.status == NO_POS:
        res.reason = "position not in the position table: " + ", ".join(res.stock)
    elif res.position is not None and res.position.sumber == "contoh":
        res.reason = "position from the EXAMPLE table (not from the team yet)"
    return res


# ------------------------------------------------------------------ keluaran
def to_tm_message(res: LookupResult) -> dict:
    """Message for the TM software / the next module (AMR, arm). Provisional format until the team agrees on the
    contract: one flat JSON object, English keys, empty value = "" (not null) so it is easy to read on the TM side."""
    req, box, pos = res.request, res.box, res.position
    return {
        "time": res.time,
        "request_text": res.text,
        "status": res.status,
        "brand": brand_of(req.product) if req else "",
        "product": req.product if req else "",
        "diameter_mm": "" if req is None or req.diameter is None else req.diameter,
        "length_mm": "" if req is None or req.length is None else req.length,
        "box_id": box.box_id if box else "",
        "expiry": box.expiry if box else "",
        "rack": pos.rak if pos else "",
        "level": pos.level if pos else "",
        "column": pos.kolom if pos else "",
        "section": pos.seksi if pos else "",
        "slot": "" if res.slot is None else res.slot,
        "section_boxes": res.section_boxes or "",
        "stock_count": len(res.stock),
        "needs_doctor_confirmation": True,      # always: the final confirmation is the doctor's (meeting 5 Oct)
        "reason": res.reason,
    }


def to_text(res: LookupResult) -> str:
    """Short text for the doctor's screen / the log: what the system heard and decided."""
    lines = [f"Request    : {res.text}"]
    if res.request is not None:
        lines.append(f"Understood : {describe_request(res.request)}")
    lines.append(f"Status     : {TEKS_STATUS[res.status]}")
    if res.box is not None:
        exp = f", expiry {res.box.expiry}" if res.box.expiry else ""
        lines.append(f"Box        : {res.box.box_id} ({res.box.label()}{exp})")
    if res.position is not None:
        slot = "" if res.slot is None else f" (box {res.slot} of {res.section_boxes} from the section's left end)"
        lines.append(f"Position   : {res.position}{slot}")
    if res.stock:
        lines.append(f"Stock      : {len(res.stock)} box(es) ({', '.join(res.stock)})")
    if res.reason:
        lines.append(f"Note       : {res.reason}")
    return "\n".join(lines)


def append_log(path: str | pathlib.Path, res: LookupResult) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_tm_message(res), ensure_ascii=False) + "\n")
