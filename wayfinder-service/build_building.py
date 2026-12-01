#!/usr/bin/env python3
"""
build_building.py: join per-floor parses into one routable building.

  python build_building.py PREFIX "Building name" [--ground KEY] [--levels SPEC] [--out demo]

  PREFIX   the name used with run_floor.py: this reads floors/<PREFIX>_p<N>.json/.pkl
  --levels which page is which floor, bottom to top, e.g. "1=B,2=1,3=2".
           Left out, floors are worked out from the room numbers on each page.
  --ground the floor whose outside doors are at street level (default: floor 1)
  --edits  a JSON list of corrections, applied on top of what the parser found:
             {"op":"label","page":2,"at":[x,y],"id":"A101SW","type":"stairs"}   name or retype a space
             {"op":"door","page":2,"a":[x,y],"b":[x,y]}                         open a way through
             {"op":"wall","page":2,"a":[x,y],"b":[x,y]}                         close a way through
             {"op":"link","kind":"stairs","a":{"page":2,"at":[x,y]},"b":{"page":3,"at":[x,y]}}
           Points are PDF page coordinates, so they survive a re-parse at another scale.

  1. Work out the building's room-number style and which page is which floor.
  2. Align every floor to a common frame (wall cross-correlation).
  3. Fill room numbers the OCR missed from the floor above or below.
  4. Link stairwells and elevators that stack across floors into shafts.
  5. Check which rooms can be reached from the main network.
  6. Write <out>/<PREFIX>.json and list it in <out>/buildings.json for the demo page.
"""
import argparse, base64, gzip, json, pickle, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
ap.add_argument("name", nargs="?")
ap.add_argument("--ground")
ap.add_argument("--levels")
ap.add_argument("--out", default="demo")
ap.add_argument("--edits", help="JSON file of corrections made by a person (see the review editor)")
args = ap.parse_args()
PREFIX = args.prefix
NAME = args.name or PREFIX.upper()
FT_M = 0.3048
CELL = 0.25      # parser segmentation grid, ft
WCELL = 0.5      # routing grid, ft
PRIVATE = {"room", "attached", "unknown", "mechanical", "service", "janitor", "restroom"}

log = print
F = []
pages = sorted(int(re.search(r"_p(\d+)\.json$", p.name).group(1)) for p in Path("floors").glob(f"{PREFIX}_p*.json")
               if Path(str(p)[:-5] + ".pkl").exists())
if not pages:
    sys.exit(f"No parsed floors found. Run run_floor.py first so floors/{PREFIX}_p1.json and .pkl exist.")
for page in pages:
    J = json.loads(Path(f"floors/{PREFIX}_p{page}.json").read_text())
    D = pickle.load(open(f"floors/{PREFIX}_p{page}.pkl", "rb"))
    F.append({"page": page, "J": J, "D": D, "k": D["k"], "roi": D["roi"]})
# --------------------------------------------------------------------------- #
# Corrections made by a person. They are kept apart from the parser's output and
# applied here, so parsing a page again never loses them.
# --------------------------------------------------------------------------- #
EDITS = json.loads(Path(args.edits).read_text()) if args.edits else []
edit_report = {}
by_page = {f["page"]: f for f in F}


def note(e, ok, msg=""):
    edit_report[e.get("n")] = {"n": e.get("n"), "ok": ok, "note": msg}


def region4_at(f, pt):
    """Region of the parser's own grid under a PDF point, looking up to 2 ft around it."""
    reg = f["D"]["reg"]
    x, y = int((pt[0] - f["roi"][0]) * f["k"] / CELL), int((pt[1] - f["roi"][1]) * f["k"] / CELL)
    if not (0 <= x < reg.shape[1] and 0 <= y < reg.shape[0]):
        return 0
    for r in range(0, 9):
        win = reg[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        vals = win[win > 0]
        if len(vals):
            return int(Counter(vals.tolist()).most_common(1)[0][0])
    return 0


for e in EDITS:
    if e["op"] != "label":
        continue
    f = by_page.get(e["page"])
    r = region4_at(f, e["at"]) if f else 0
    s_ = next((q for q in f["J"]["spaces"] if q["region"] == r), None) if r else None
    if not s_:
        note(e, False, "no space at that point" if f else "that page is not in the building")
        continue
    s_.setdefault("orig_type", s_["type"])
    s_["id"] = (e.get("id") or "").strip() or None
    if e.get("type"):
        s_["type"] = e["type"]
    s_["locked"] = True          # nothing below may change this space's name or type
    note(e, True)

# each page has its own scale (f["k"], feet per PDF point): a basement is sometimes drawn
# larger or smaller than the floors above it. Everything below works in feet.

# --------------------------------------------------------------------------- #
# 0. Room-number style and floor order
# --------------------------------------------------------------------------- #
# A room number is  [wing letters] [floor digits] [room digits] [suffix letters]:
#   1425 (Duren)   W0737 (Jester West)   A101, D141HL (Brackenridge)   109SW (Andrews)
ID_RE = re.compile(r"([A-Z]{0,2})(\d{2,5})([A-Z]{0,3})")
E_RE = re.compile(r"E(\d{1,2})\.(\w+)")           # elevator car labels such as E2.4


def split_id(rid):
    m = ID_RE.fullmatch(rid or "")
    return m.groups() if m else None


for f in F:
    f["raw_ids"] = [g for g in (split_id(s["id"]) for s in f["J"]["spaces"]) if g]
allg = [g for f in F for g in f["raw_ids"]]
if not allg:
    sys.exit("No room numbers were read on any floor, so the floors can't be told apart.")
NDIG = Counter(len(g[1]) for g in allg).most_common(1)[0][0]
_pc = Counter(g[0] for g in allg if len(g[1]) == NDIG)
PREFIXES = {p for p, n in _pc.items() if n >= max(3, 0.03 * sum(_pc.values()))} or {_pc.most_common(1)[0][0]}


def lead_share(f, L):
    c = Counter(g[1][:L] for g in f["raw_ids"] if len(g[1]) == NDIG and g[0] in PREFIXES)
    n = sum(c.values())
    return (c.most_common(1)[0][0], c.most_common(1)[0][1] / n, n) if n else (None, 0, 0)


# how many of the digits name the floor: two if nearly every room on a floor shares its first two
FL = 1
if NDIG >= 4:
    sh = [lead_share(f, 2)[1] for f in F if lead_share(f, 2)[2] >= 6]
    if sh and float(np.median(sh)) >= 0.85:
        FL = 2
for f in F:
    f["fd"] = lead_share(f, FL)[0]

if args.levels:
    spec = dict(x.split("=") for x in args.levels.split(","))
    F = [f for f in F if str(f["page"]) in spec]
    for f in F:
        key, _, nm = spec[str(f["page"])].partition(":")
        f["key"] = key
        f["name"] = nm or ("Basement" if key == "B" else f"Floor {key[:-1]} mezzanine" if key.endswith("M") else f"Floor {key}")
        if f["fd"] is None:
            f["fd"] = (("0" if key == "B" else re.sub(r"\D", "", key)) or "0").zfill(FL)
else:
    # pages run bottom to top; the floor comes from the room numbers on the page
    for i, f in enumerate(F):
        if f["fd"] is None:
            f["fd"] = str(int(F[i - 1]["fd"]) + 1).zfill(FL) if i else "1".zfill(FL)
    seen = Counter()
    for f in F:
        n = int(f["fd"])
        seen[n] += 1
        if n == 0:
            f["key"], f["name"] = ("B", "Basement") if seen[n] == 1 else (f"B{seen[n]}", f"Basement {seen[n]}")
        elif seen[n] == 1:
            f["key"], f["name"] = str(n), f"Floor {n}"
        else:
            f["key"], f["name"] = f"{n}M", f"Floor {n} mezzanine"
keys = [f["key"] for f in F]
if len(set(keys)) != len(keys):
    sys.exit(f"Two pages came out as the same floor ({keys}). Say which page is which with --levels.")
log(f"room numbers: {NDIG} digits, {FL} for the floor, wing letters {sorted(PREFIXES)}")
log("floors: " + ", ".join(f"p{f['page']}={f['key']}" for f in F))


def tok(f, rid):
    """(wing, room digits, suffix) if rid is a room number that belongs on floor f."""
    g = split_id(rid)
    if not g or len(g[1]) != NDIG or g[0] not in PREFIXES or not g[1].startswith(f["fd"]):
        return None
    return g[0], g[1][FL:], g[2]


def compose(f, t):
    return t[0] + f["fd"] + t[1] + t[2]


def suffix(rid):
    g = split_id(rid)
    return g[2] if g else ""


HAS_E = sum(bool(E_RE.fullmatch(s["id"] or "")) for f in F for s in f["J"]["spaces"]) >= 2
if args.ground:
    GROUND = args.ground
elif "1" in keys:
    GROUND = "1"
else:
    GROUND = max(F, key=lambda f: sum(bool(d.get("entrance")) for d in f["J"]["doors"]))["key"]
if GROUND not in keys:
    sys.exit(f"--ground {GROUND} is not one of the floors {keys}.")

# --------------------------------------------------------------------------- #
# 1. Alignment: floor i gets an offset (pt) into the frame of the first floor
# --------------------------------------------------------------------------- #

def page_raster(f, res_ft):
    """Wall mask in page coordinates at res_ft per cell."""
    w = f["D"]["walls"]
    step = int(round(res_ft / CELL))
    h2, w2 = w.shape[0] // step, w.shape[1] // step
    small = w[:h2 * step, :w2 * step].reshape(h2, step, w2, step).max(axis=(1, 3))
    ox, oy = int(round(f["roi"][0] * f["k"] / res_ft)), int(round(f["roi"][1] * f["k"] / res_ft))
    return small, ox, oy


def align(a, b, wide=False):
    """Shift (ft) to add to b's page coords so its walls land on a's."""
    res = 1.0
    A, ax, ay = page_raster(a, res)
    B, bx, by = page_raster(b, res)
    Hh = max(A.shape[0] + ay, B.shape[0] + by) + 64
    Ww = max(A.shape[1] + ax, B.shape[1] + bx) + 64
    PA = np.zeros((Hh, Ww), np.float32); PA[ay:ay + A.shape[0], ax:ax + A.shape[1]] = A
    PB = np.zeros((Hh, Ww), np.float32); PB[by:by + B.shape[0], bx:bx + B.shape[1]] = B
    PA = cv2.GaussianBlur(PA, (0, 0), 1.0); PB = cv2.GaussianBlur(PB, (0, 0), 1.0)
    corr = np.fft.irfft2(np.fft.rfft2(PA) * np.conj(np.fft.rfft2(PB)), s=PA.shape)
    # sheets of one building are drawn at nearly the same spot: look within +-25 ft.
    # A floor drawn at another scale sits somewhere else on its sheet: look everywhere.
    lim = 25 if abs(a["k"] - b["k"]) < 0.01 * a["k"] and not wide else max(Hh, Ww)
    yy = np.minimum(np.arange(Hh), Hh - np.arange(Hh))[:, None]
    xx = np.minimum(np.arange(Ww), Ww - np.arange(Ww))[None, :]
    corr = np.where((yy <= lim) & (xx <= lim), corr, -1)
    iy, ix = np.unravel_index(corr.argmax(), corr.shape)
    dy = iy if iy < Hh / 2 else iy - Hh
    dx = ix if ix < Ww / 2 else ix - Ww
    # refine at 0.25 ft around the coarse answer
    A4, ax4, ay4 = page_raster(a, CELL)
    B4, bx4, by4 = page_raster(b, CELL)
    A4 = cv2.dilate(A4, np.ones((3, 3), np.uint8))
    best = (-1, 0, 0)
    for sy in range(-6, 7):
        for sx in range(-6, 7):
            oy = by4 + int(dy / CELL) + sy - ay4
            ox = bx4 + int(dx / CELL) + sx - ax4
            y0, x0 = max(0, oy), max(0, ox)
            y1, x1 = min(A4.shape[0], oy + B4.shape[0]), min(A4.shape[1], ox + B4.shape[1])
            if y1 <= y0 or x1 <= x0:
                continue
            sc = int((A4[y0:y1, x0:x1] & B4[y0 - oy:y1 - oy, x0 - ox:x1 - ox]).sum())
            if sc > best[0]:
                best = (sc, sx, sy)
    return dx + best[1] * CELL, dy + best[2] * CELL, best[0] / max(1, int(B4.sum()))


F[0]["off"] = (0.0, 0.0)
for i in range(1, len(F)):
    dx, dy, frac = align(F[i - 1], F[i])
    how = "walls"
    if frac < 0.75:
        # a poor match: the floor may sit further away on its sheet than usual
        dx2, dy2, frac2 = align(F[i - 1], F[i], wide=True)
        if frac2 > frac + 0.1:
            dx, dy, frac, how = dx2, dy2, frac2, "walls, wide search"
    if frac < 0.6:
        # weak wall match (very different floor): trust elevator labels if both floors have them
        def epos(f):
            out = {}
            for s_ in f["J"]["spaces"]:
                m = re.fullmatch(r"E(\d{1,2})\.\w+", s_["id"] or "")
                if m:
                    out[m.group(1)] = (f["roi"][0] * f["k"] + s_["label_at"][0] / FT_M, f["roi"][1] * f["k"] + s_["label_at"][1] / FT_M)
            return out
        pa, pb = epos(F[i - 1]), epos(F[i])
        common = sorted(set(pa) & set(pb))
        if len(common) >= 2:
            ex = float(np.median([pa[c][0] - pb[c][0] for c in common]))
            ey = float(np.median([pa[c][1] - pb[c][1] for c in common]))
            if abs(ex - dx) > 3 or abs(ey - dy) > 3:
                how = f"elevator labels (walls said {dx:+.1f}, {dy:+.1f})"
                dx, dy = round(ex * 2) / 2, round(ey * 2) / 2
    F[i]["off"] = (F[i - 1]["off"][0] + dx, F[i - 1]["off"][1] + dy)
    F[i]["align_overlap"] = round(frac, 3)
    F[i]["align_how"] = how
    log(f"align {F[i]['key']:>2} to {F[i-1]['key']:>2}: shift ({dx:+.2f}, {dy:+.2f}) ft, {frac:.0%} wall overlap [{how}]")

# common routing grid
x0 = min(f["roi"][0] * f["k"] + f["off"][0] for f in F)
y0 = min(f["roi"][1] * f["k"] + f["off"][1] for f in F)
x1 = max(f["roi"][0] * f["k"] + f["off"][0] + f["D"]["walk"].shape[1] * WCELL for f in F)
y1 = max(f["roi"][1] * f["k"] + f["off"][1] + f["D"]["walk"].shape[0] * WCELL for f in F)
W, H = int((x1 - x0) / WCELL) + 2, int((y1 - y0) / WCELL) + 2
log(f"common grid {W} x {H} cells of {WCELL} ft")

for f in F:
    D = f["D"]
    f["sx"] = int(round((f["roi"][0] * f["k"] + f["off"][0] - x0) / WCELL))
    f["sy"] = int(round((f["roi"][1] * f["k"] + f["off"][1] - y0) / WCELL))
    h, w = D["walk"].shape
    walk = np.zeros((H, W), np.uint8); walk[f["sy"]:f["sy"] + h, f["sx"]:f["sx"] + w] = D["walk"]
    regs = cv2.resize(D["reg"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    reg = np.zeros((H, W), np.int32); reg[f["sy"]:f["sy"] + h, f["sx"]:f["sx"] + w] = regs
    f["walk"], f["reg"] = walk, reg
    f["reg4"], f["walls4"] = D["reg"], D["walls"]
    to_cell = lambda xy: [xy[0] / FT_M / WCELL + f["sx"], xy[1] / FT_M / WCELL + f["sy"]]
    f["spaces"] = []
    for s in f["J"]["spaces"]:
        m = reg == s["region"]
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        sp = {"region": s["region"], "id": s["id"], "type": s["type"], "use": s["use"],
              "area": s["area_sqft_measured"], "label": to_cell(s["label_at"]),
              "poly": [to_cell(p) for p in s["polygon"]], "mask_n": int(m.sum()),
              "cx": float(xs.mean()), "cy": float(ys.mean()), "inferred": False,
              "attached_to": s.get("attached_to"), "locked": bool(s.get("locked"))}
        f["spaces"].append(sp)
    f["by_region"] = {s["region"]: s for s in f["spaces"]}

# --------------------------------------------------------------------------- #
# 2. Fill missing or implausible room numbers from neighbouring floors
# --------------------------------------------------------------------------- #

if HAS_E:
    # this building labels its elevator cars (E2.4): anything else typed as an elevator is a guess
    for f in F:
        for s_ in f["spaces"]:
            if s_["type"] == "elevator" and not E_RE.fullmatch(s_["id"] or "") and not s_["locked"]:
                s_["type"] = "service" if s_["id"] else "unknown"

CIRC = ("corridor", "lobby")

if len(PREFIXES) == 1 and PREFIXES != {""}:
    # one wing letter for the whole building: any other letter in front is a misread
    only = next(iter(PREFIXES))
    for f in F:
        have = {s_["id"] for s_ in f["spaces"]}
        for s_ in f["spaces"]:
            g = split_id(s_["id"])
            if g and g[0] != only and len(g[0]) == len(only) and len(g[1]) == NDIG and only + g[1] + g[2] not in have and not s_["locked"]:
                s_["id"] = only + g[1] + g[2]
                have.add(s_["id"])


def valid_id(f, rid):
    if not rid:
        return False
    m = E_RE.fullmatch(rid)
    if m:
        return m.group(2) == f["key"] or not f["key"].isdigit()
    return tok(f, rid) is not None


def best_match(fa, s, fb):
    """Space on floor fb that sits under space s of floor fa: (space, IoU, share of the smaller one)."""
    vals, cnt = np.unique(fb["reg"][fa["reg"] == s["region"]], return_counts=True)
    best = None
    for r, n in zip(vals, cnt):
        t = fb["by_region"].get(int(r))
        if t and (best is None or n > best[1]):
            best = (t, int(n))
    if not best:
        return None, 0, 0
    t, n = best
    return t, n / (s["mask_n"] + t["mask_n"] - n), n / min(s["mask_n"], t["mask_n"])


def suffix_type(rid, fallback):
    return {"HL": "corridor", "EL": "lobby", "L": "lobby", "LS": "lobby", "LB": "lobby", "SW": "stairs"}.get(suffix(rid), fallback)


# how often does the room above carry the same number (floor digit aside)?
agree = total = 0
for i in range(len(F) - 1):
    a_, b_ = F[i], F[i + 1]
    for s_ in a_["spaces"]:
        ta = tok(a_, s_["id"])
        if not ta:
            continue
        t, iou, _ = best_match(a_, s_, b_)
        if t and iou >= 0.55 and tok(b_, t["id"]):
            total += 1
            agree += ta == tok(b_, t["id"])
log(f"stacking rule (same room number above and below, floor digits aside): holds for {agree}/{total} room pairs")
# only trust the floors around a room when the building really does number its rooms that way
STACKS = total >= 10 and agree >= 0.6 * total

suffixes = Counter()
for f in F:
    for s_ in f["spaces"]:
        if tok(f, s_["id"]):
            suffixes[tok(f, s_["id"])] += 1

inferred = []
for i, f in enumerate(F):
    have = {s_["id"] for s_ in f["spaces"] if valid_id(f, s_["id"])}
    for s_ in f["spaces"]:
        if s_["type"] in ("attached", "shaft") or s_["area"] < 30 or s_["locked"]:
            continue
        cur = s_["id"]
        votes = Counter()
        for j in (i - 1, i + 1, i - 2, i + 2):
            if not (0 <= j < len(F)):
                continue
            t, iou, share = best_match(f, s_, F[j])
            if not t or not valid_id(F[j], t["id"]):
                continue
            wgt = 2 if abs(j - i) == 1 else 1
            m = E_RE.fullmatch(t["id"])
            if m:
                if iou >= 0.5:
                    votes[(f"E{m.group(1)}.{f['key']}", "elevator", None)] += wgt
            elif STACKS and (iou >= 0.55 or (t["type"] in CIRC and share >= 0.7 and 0.4 < s_["mask_n"] / t["mask_n"] < 2.5)
                             or (suffix(t["id"]) == "SW" and share >= 0.6)):
                votes[(compose(f, tok(F[j], t["id"])), t["type"], t["use"])] += wgt
        top = votes.most_common(1)[0] if votes else None
        new = None
        if valid_id(f, cur):
            # a truncated read ("5200H") completed from the floors around it
            if top and top[1] >= 2 and top[0][0].startswith(cur) and suffix(top[0][0]) in ("HL", "EL", "SW") \
                    and suffix(cur) != suffix(top[0][0]):
                new = top[0]
        elif split_id(cur) and len(split_id(cur)[1]) == NDIG and split_id(cur)[0] in PREFIXES \
                and (split_id(cur)[0], split_id(cur)[1][FL:], split_id(cur)[2]) in suffixes \
                and not (top and top[1] >= 3 and top[0][0] != compose(f, (split_id(cur)[0], split_id(cur)[1][FL:], split_id(cur)[2]))):
            # right shape, wrong floor digits: the reader confused the start of the number
            rid = compose(f, (split_id(cur)[0], split_id(cur)[1][FL:], split_id(cur)[2]))
            new = (rid, suffix_type(rid, s_["type"] if s_["type"] not in ("unknown", "outdoor?") else "room"), s_["use"])
        elif top:
            new = top[0]
        if new and new[0] in have and new[0] != cur and not cur and new[1] in CIRC and s_["type"] in ("unknown", "outdoor?"):
            # an unlabeled piece of a hallway whose number is already used on this floor
            s_.update(type=new[1], was_outdoor=s_["type"] == "outdoor?")
            continue
        if not new or new[0] == cur or new[0] in have:
            continue
        rid, typ, use = new
        inferred.append((f["key"], cur, rid))
        s_.update(id=rid, inferred=True, was_outdoor=s_["type"] == "outdoor?")
        if s_["type"] in ("unknown", "room", "outdoor?") or typ == "elevator":
            s_["type"], s_["use"] = suffix_type(rid, typ), use or s_["use"]
        have.add(rid)
    f["n_inferred"] = sum(s_["inferred"] for s_ in f["spaces"])
log(f"room numbers filled in or repaired from neighbouring floors: {len(inferred)}")
for key, old, new in inferred:
    log(f"   floor {key}: {old or '(none)'} -> {new}")

for f in F:
    have = {s_["id"] for s_ in f["spaces"]}
    for s_ in f["spaces"]:
        if s_["locked"]:
            continue
        rid = s_["id"] or ""
        suf = suffix(rid)
        if len(suf) == 3 and suf.startswith("SW") and rid[:-1] not in have:
            rid = s_["id"] = rid[:-1]               # "UP"/"DN" stair notes glued to the label
        if suf == "H" and len(split_id(rid)[1]) == NDIG and rid + "L" not in have:
            rid = s_["id"] = rid + "L"
        suf = suffix(rid)
        if E_RE.fullmatch(rid):
            s_["type"] = "elevator"
        elif suf == "SW":
            s_["type"] = "stairs"
        elif suf == "HL" and valid_id(f, rid):
            s_["type"] = "corridor"
        elif suf == "EL" and valid_id(f, rid):
            s_["type"] = "lobby"
        # a number that doesn't fit this floor and couldn't be repaired is no label
        if rid and not valid_id(f, rid) and not E_RE.fullmatch(rid):
            s_["bad_id"], s_["id"] = rid, None

# --------------------------------------------------------------------------- #
# 2b. Open boundaries and elevator doors
# --------------------------------------------------------------------------- #
clear4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
for f in F:
    for s_ in f["spaces"]:
        if (s_.get("was_outdoor") or s_["locked"]) and s_["type"] not in ("outdoor?", "shaft"):
            m4 = ((f["reg4"] == s_["region"]) & (cv2.dilate(f["walls4"], clear4) == 0)).astype(np.uint8)
            h2, w2 = f["D"]["walk"].shape
            f["walk"][f["sy"]:f["sy"] + h2, f["sx"]:f["sx"] + w2] |= cv2.resize(m4, (w2, h2), interpolation=cv2.INTER_NEAREST)

# These plans outline every space, so two hallways (or a hallway and a lobby) are
# often separated by a single drawn line with no wall behind it. Open those.
n_open = 0
for f in F:
    reg4, walls4 = f["reg4"], f["walls4"]
    circ = [s_["region"] for s_ in f["spaces"] if s_["type"] in CIRC]
    if len(circ) < 2:
        continue
    Lc = np.where(np.isin(reg4, circ), reg4, 0).astype(np.float32)
    k5 = np.ones((5, 5), np.uint8)
    mx = cv2.dilate(Lc, k5)
    mn = -cv2.dilate(-np.where(Lc > 0, Lc, 1e9).astype(np.float32), k5)
    Z = ((reg4 == 0) & (mn < 1e8) & (mx != mn)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(Z, 8)
    keep = np.isin(lab, [j for j in range(1, n) if st[j, 4] >= 8])
    n_open += int(sum(st[j, 4] >= 8 for j in range(1, n)))
    carve = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) & ((Lc > 0) | keep).astype(np.uint8)
    h2, w2 = f["D"]["walk"].shape
    c2 = cv2.resize(carve, (w2, h2), interpolation=cv2.INTER_NEAREST)
    f["walk"][f["sy"]:f["sy"] + h2, f["sx"]:f["sx"] + w2] |= c2
log(f"open boundaries between hallways and lobbies: {n_open}")

# Inside hallways and lobbies, keep no clearance from line work: dashed lines (soffits,
# door headers) cross them, and the cost grid already keeps routes off the walls.
for f in F:
    h2, w2 = f["D"]["walk"].shape
    for s_ in f["spaces"]:
        if s_["type"] in CIRC:
            m4 = (f["reg4"] == s_["region"]).astype(np.uint8)
            f["walk"][f["sy"]:f["sy"] + h2, f["sx"]:f["sx"] + w2] |= (cv2.resize(m4 * 255, (w2, h2), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)

# Hallways and lobbies that touch but still aren't connected (a door drawn in a way the
# parser doesn't know, such as a 180-degree swing): assume an opening where they meet.
n_assumed = 0
for f in F:
    circ = [s_ for s_ in f["spaces"] if s_["type"] in CIRC]
    for a_ in circ:
        n, lab = cv2.connectedComponents(f["walk"], connectivity=4)
        wa = (f["reg"] == a_["region"]) & (f["walk"] > 0)
        if not wa.any():
            continue
        dist = cv2.distanceTransform((~wa).astype(np.uint8), cv2.DIST_L2, 3)
        ca = set(np.unique(lab[wa]))
        for b_ in circ:
            if b_["region"] <= a_["region"]:
                continue
            wb = (f["reg"] == b_["region"]) & (f["walk"] > 0)
            if not wb.any() or (ca & set(np.unique(lab[wb]))):
                continue
            d = np.where(wb, dist, 1e9)
            by, bx = np.unravel_index(d.argmin(), d.shape)
            if d[by, bx] > 5 / WCELL:
                continue
            ay, ax = np.nonzero(wa)
            j = int(np.argmin((ax - bx) ** 2 + (ay - by) ** 2))
            cv2.line(f["walk"], (int(ax[j]), int(ay[j])), (int(bx), int(by)), 1, 3)
            n_assumed += 1
            n, lab = cv2.connectedComponents(f["walk"], connectivity=4)
            ca = set(np.unique(lab[wa]))
log(f"assumed openings between touching hallways/lobbies: {n_assumed}")


def cell_of(f, pt):
    """Routing-grid cell of a PDF point on floor f."""
    return (int(round((pt[0] - f["roi"][0]) * f["k"] / WCELL + f["sx"])),
            int(round((pt[1] - f["roi"][1]) * f["k"] / WCELL + f["sy"])))


def space_at(f, c):
    """Space under a routing-grid cell, looking up to 2 ft around it."""
    x, y = c
    if not (0 <= x < W and 0 <= y < H):
        return None
    for r in range(0, 5):
        win = f["reg"][max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        for v in Counter(win[win > 0].tolist()).most_common():
            if int(v[0]) in f["by_region"]:
                return f["by_region"][int(v[0])]
    return None


# corrections: doors a person added
for e in EDITS:
    if e["op"] == "door":
        f = by_page.get(e["page"])
        if not f:
            note(e, False, "that page is not in the building"); continue
        cv2.line(f["walk"], cell_of(f, e["a"]), cell_of(f, e["b"]), 1, 3)
        note(e, True)

# Elevators: doors slide, so no swing is drawn, and the car is often full of label ink.
# Cluster labeled cars by position into shafts, give every floor between a shaft's
# lowest and highest stop a stop of its own, and link each to the nearest hallway.
# Buildings that don't label their cars: use the spaces the parser typed as elevators
# (an "E" suffix, or an X drawn across a car-sized space) and keep the ones that stack.
cars = []
for i, f in enumerate(F):
    for s_ in f["spaces"]:
        m = E_RE.fullmatch(s_["id"] or "")
        if m:
            cars.append((i, s_["cx"], s_["cy"], m.group(1), s_))
        elif not HAS_E and s_["type"] == "elevator":
            cars.append((i, s_["cx"], s_["cy"], None, s_))
    # cars with no label at all: car-sized boxes that open off an elevator lobby (suffix EL)
    taken = {id(c[4]) for c in cars}
    for lob in [s_ for s_ in f["spaces"] if suffix(s_["id"] or "") == "EL" and valid_id(f, s_["id"])]:
        near = cv2.dilate((f["reg"] == lob["region"]).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        for r in np.unique(f["reg"][near]):
            s_ = f["by_region"].get(int(r))
            if not s_ or id(s_) in taken or valid_id(f, s_["id"]) or s_["type"] not in ("unknown", "shaft", "service", "elevator"):
                continue
            ys, xs = np.nonzero(f["reg"] == s_["region"])
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if 30 <= s_["area"] <= 110 and max(bw, bh) <= 1.8 * min(bw, bh) and s_["mask_n"] >= 0.6 * bw * bh:
                cars.append((i, s_["cx"], s_["cy"], None, s_))
                taken.add(id(s_))
clusters = []
for c in cars:
    for cl in clusters:
        if abs(np.mean([q[1] for q in cl]) - c[1]) < 12 and abs(np.mean([q[2] for q in cl]) - c[2]) < 12:
            cl.append(c); break
    else:
        clusters.append([c])
elev_shafts = []
clusters.sort(key=lambda cl: (np.mean([q[1] for q in cl]), np.mean([q[2] for q in cl])))
n_auto = 0
used_nums = {c[3] for cl in clusters for c in cl if c[3] is not None}
for cl in clusters:
    lvls = sorted({c[0] for c in cl})
    labeled = any(c[3] is not None for c in cl)
    # an unlabeled guess must show up on most of the floors it spans to count as a shaft
    if len(lvls) < 2 or (not labeled and len(lvls) < max(2, 0.5 * (lvls[-1] - lvls[0] + 1))):
        if not labeled:
            for c in cl:
                c[4]["type"] = "service" if c[4]["id"] else "unknown"
        continue
    mx_, my_ = float(np.mean([c[1] for c in cl])), float(np.mean([c[2] for c in cl]))
    if labeled:
        num = Counter(c[3] for c in cl if c[3] is not None).most_common(1)[0][0]
    else:
        n_auto += 1
        while str(n_auto) in used_nums:
            n_auto += 1
        num = str(n_auto)
    stops = []
    for lv in range(lvls[0], lvls[-1] + 1):
        f = F[lv]
        here = [c for c in cl if c[0] == lv]
        ex, ey = (int(round(here[0][1])), int(round(here[0][2]))) if here else (int(round(mx_)), int(round(my_)))
        circ_mask = np.isin(f["reg"], [s_["region"] for s_ in f["spaces"] if s_["type"] in CIRC]) & (f["walk"] > 0)
        cy_, cx_ = np.nonzero(circ_mask)
        if not len(cx_):
            continue
        j = int(np.argmin((cx_ - ex) ** 2 + (cy_ - ey) ** 2))
        if (cx_[j] - ex) ** 2 + (cy_[j] - ey) ** 2 > (14 / WCELL) ** 2:
            continue                      # no hallway next to the shaft on this floor
        cv2.circle(f["walk"], (ex, ey), 2, 1, -1)
        cv2.line(f["walk"], (ex, ey), (int(cx_[j]), int(cy_[j])), 1, 3)
        if here:
            here[0][4]["force_anchor"] = (ex, ey)
            here[0][4]["type"] = "elevator"
            if labeled or not here[0][4]["id"]:
                here[0][4]["id"] = f"E{num}.{f['key']}"
        stops.append([lv, ex, ey, here[0][4]["id"] if here else f"E{num}.{f['key']}"])
    if len(stops) >= 2:
        elev_shafts.append({"kind": "elevator", "name": f"Elevator {num}", "stops": stops})

# A stair outlined in two pieces (the flight and its landing, only one of them labeled)
# is one stair: join the unlabeled piece to the labeled piece it touches.
n_joined = 0
for f in F:
    st_ = [s_ for s_ in f["spaces"] if s_["type"] == "stairs"]
    for u in [s_ for s_ in st_ if not s_["id"]]:
        mu = (f["reg"] == u["region"])
        wu = mu & (f["walk"] > 0)
        if not wu.any():
            continue
        near = cv2.dilate(mu.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        for v in [s_ for s_ in st_ if s_["id"]]:
            wv = (f["reg"] == v["region"]) & (f["walk"] > 0)
            if not (near & (f["reg"] == v["region"])).any() or not wv.any():
                continue
            d = np.where(wv, cv2.distanceTransform((~wu).astype(np.uint8), cv2.DIST_L2, 3), 1e9)
            by, bx = np.unravel_index(d.argmin(), d.shape)
            if d[by, bx] > 6 / WCELL:
                continue
            uy_, ux_ = np.nonzero(wu)
            j = int(np.argmin((ux_ - bx) ** 2 + (uy_ - by) ** 2))
            cv2.line(f["walk"], (int(ux_[j]), int(uy_[j])), (int(bx), int(by)), 1, 3)
            n_joined += 1
            break
log(f"stair pieces joined to their labeled landing: {n_joined}")

# corrections: stairs and elevators a person linked between two floors
manual_links = []
for e in EDITS:
    if e["op"] != "link":
        continue
    ends = []
    for end in (e["a"], e["b"]):
        f = by_page.get(end["page"])
        sp = space_at(f, cell_of(f, end["at"])) if f else None
        if sp:
            ends.append((F.index(f), sp, cell_of(f, end["at"])))
    kind = e.get("kind", "stairs")
    if len(ends) < 2:
        note(e, False, "no space under one end of the link"); continue
    (i, s, pa), (j, t, pb) = sorted(ends, key=lambda q: q[0])
    if i == j:
        note(e, False, "both ends are on the same floor"); continue
    if kind == "stairs" and j - i != 1:
        note(e, False, "stairs link one floor at a time"); continue
    for lv, sp, p in ((i, s, pa), (j, t, pb)):
        f = F[lv]
        sp["type"], sp["locked"], sp["force_anchor"] = kind, True, p
        if kind == "stairs":
            f["walk"][f["reg"] == sp["region"]] = 1        # treads often fill a stairwell edge to edge
        cv2.circle(f["walk"], p, 2, 1, -1)
        if kind == "elevator":
            # like the automatic cars: a way from the car to the nearest hallway
            cm = np.isin(f["reg"], [q["region"] for q in f["spaces"] if q["type"] in CIRC]) & (f["walk"] > 0)
            cy_, cx_ = np.nonzero(cm)
            if len(cx_):
                q = int(np.argmin((cx_ - p[0]) ** 2 + (cy_ - p[1]) ** 2))
                if (cx_[q] - p[0]) ** 2 + (cy_[q] - p[1]) ** 2 <= (14 / WCELL) ** 2:
                    cv2.line(f["walk"], p, (int(cx_[q]), int(cy_[q])), 1, 3)
    manual_links.append((kind, i, s, j, t))
    note(e, True)


def apply_walls():
    """Corrections: ways through that a person closed."""
    for e in EDITS:
        if e["op"] == "wall":
            f = by_page.get(e["page"])
            if not f:
                note(e, False, "that page is not in the building"); continue
            a_, b_ = cell_of(f, e["a"]), cell_of(f, e["b"])
            cv2.line(f["walk"], a_, b_, 0, 3)
            if "outm" in f:
                cv2.line(f["outm"], a_, b_, 0, 3)
            note(e, True)


apply_walls()


def anchor(f, s):
    """Deepest walkable cell of the space."""
    if s.get("force_anchor"):
        return s["force_anchor"]
    m = ((f["reg"] == s["region"]) & (f["walk"] > 0)).astype(np.uint8)
    if not m.any():
        return None
    if s["type"] == "stairs":
        # stay next to the label: an open stair can share its outline with a hallway
        ys, xs = np.nonzero(m)
        j = int(np.argmin((xs - s["label"][0]) ** 2 + (ys - s["label"][1]) ** 2))
        return int(xs[j]), int(ys[j])
    d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return int(x), int(y)


for f in F:
    for s in f["spaces"]:
        s["anchor"] = anchor(f, s)

# which part of each floor's walkable area holds most of its rooms
for f in F:
    _, lab_ = cv2.connectedComponents(f["walk"], connectivity=4)
    c_ = Counter(int(lab_[s["anchor"][1], s["anchor"][0]]) for s in f["spaces"] if s["id"] and s["anchor"])
    f["pre_lab"], f["pre_main"] = lab_, (c_.most_common(1)[0][0] if c_ else -1)

links = []          # (kind, level a, space a, level b, space b)
promoted = []
for kind in ("stairs",):
    for i in range(len(F) - 1):
        a, b = F[i], F[i + 1]
        for s in a["spaces"]:
            if s["type"] != kind or not s["anchor"]:
                continue
            ma = a["reg"] == s["region"]
            hit = Counter(int(r) for r in b["reg"][ma] if r)
            best = None
            # a stair is sometimes outlined in two pieces (the flight and its landing): of the
            # pieces under this one, take the one that connects to the rest of that floor
            cands = []
            for r, n in hit.most_common(6):
                t = b["by_region"].get(r)
                if t and t["anchor"] and t["type"] == kind and n / min(s["mask_n"], t["mask_n"]) >= 0.2:
                    main_ = int(b["pre_lab"][t["anchor"][1], t["anchor"][0]]) == b["pre_main"]
                    cands.append((n / min(s["mask_n"], t["mask_n"]) >= 0.4, main_, bool(t["id"]), n, t))
            if cands:
                strong = [c for c in cands if c[0]]
                top = max(strong, key=lambda c: c[3]) if strong else None
                if top and (top[1] or not any(c[1] for c in cands)):
                    best = top[4]                     # the usual case: the biggest overlap
                else:
                    best = max(cands, key=lambda c: (c[1], c[2], c[3]))[4]
            for r, n in ([] if best else hit.most_common(4)):
                t = b["by_region"].get(r)
                if not t or not t["anchor"]:
                    continue
                if n / min(s["mask_n"], t["mask_n"]) < 0.4:
                    continue
                # same footprint, but the parser didn't recognise it on that floor
                if t["type"] in ("unknown", "room") and not valid_id(b, t["id"]) and 0.6 < s["mask_n"] / t["mask_n"] < 1.6:
                    t["type"] = kind; promoted.append((b["key"], kind)); best = t; break
            if best:
                links.append((kind, i, s, i + 1, best))
for kind, i, s, j, t in manual_links:
    if kind == "stairs" and not any(l[1] == i and l[2] is s and l[4] is t for l in links):
        links.append(("stairs", i, s, j, t))
# a linked elevator joins the shaft it belongs to, or starts a new one
for kind, i, s, j, t in manual_links:
    if kind != "elevator":
        continue
    stop_i = [i, s["anchor"][0], s["anchor"][1], s["id"] or f"E.{F[i]['key']}"]
    stop_j = [j, t["anchor"][0], t["anchor"][1], t["id"] or f"E.{F[j]['key']}"]
    home = None
    for sh in elev_shafts:
        for st in sh["stops"]:
            for cand in (stop_i, stop_j):
                if st[0] == cand[0] and abs(st[1] - cand[1]) <= 12 and abs(st[2] - cand[2]) <= 12:
                    home = sh
    if home is None:
        nums = {sh["name"] for sh in elev_shafts}
        n_new = 1
        while f"Elevator {n_new}" in nums:
            n_new += 1
        home = {"kind": "elevator", "name": f"Elevator {n_new}", "stops": []}
        elev_shafts.append(home)
    for cand in (stop_i, stop_j):
        if not any(st[0] == cand[0] for st in home["stops"]):
            home["stops"].append(cand)
    home["stops"].sort(key=lambda st: st[0])
n_elev_links = sum(len(e["stops"]) - 1 for e in elev_shafts)
log(f"vertical links: {len(links)} stair, {n_elev_links} elevator; {len(promoted)} stairwells recognised from the floor below")

# chain links into shafts
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for kind, i, s, j, t in links:
    parent[find((i, s["region"]))] = find((j, t["region"]))
groups = defaultdict(list)
for kind, i, s, j, t in links:
    for lv, sp in ((i, s), (j, t)):
        groups[find((lv, sp["region"]))].append((lv, sp, kind))
shafts = []
for root, mem in groups.items():
    stops = {}
    for lv, sp, kind in mem:
        stops[lv] = sp
    kind = mem[0][2]
    lv_sorted = sorted(stops)
    ids = [stops[lv]["id"] for lv in lv_sorted if stops[lv]["id"]]
    suf = Counter(g[0] + g[1][FL:] for g in (split_id(i_) for i_ in ids) if g and len(g[1]) == NDIG)
    nm = f"Stair {suf.most_common(1)[0][0]}" if suf else "Stair"
    shafts.append({"kind": kind, "name": nm,
                   "stops": [[lv, stops[lv]["anchor"][0], stops[lv]["anchor"][1], stops[lv]["id"]] for lv in lv_sorted]})
shafts += elev_shafts
shafts.sort(key=lambda s: (s["kind"], s["name"]))
for s in shafts:
    log(f"   {s['name']:<12} {s['kind']:<8} floors {' '.join(F[st[0]]['key'] for st in s['stops'])}")

# --------------------------------------------------------------------------- #
# 3b. Outdoors on the ground level
# --------------------------------------------------------------------------- #
# Wings that don't connect indoors are usually reached by walking outside. On the ground
# level, the area around the building is walkable and every exterior door is a way in.
# Nothing outdoors is on the plan (paths, fences, planting), so this is a best guess.
n_ext = 0
for f in F:
    f["outm"] = np.zeros((H, W), np.uint8)
    if f["key"] != GROUND:
        continue
    D = f["D"]
    h2, w2 = D["walk"].shape
    keep_off = cv2.dilate(f["walls4"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    o4 = (D["outdoor"] > 0) & (keep_off == 0)
    o2 = cv2.resize(o4.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST)
    f["outm"][f["sy"]:f["sy"] + h2, f["sx"]:f["sx"] + w2] = o2
    f["outm"][f["reg"] > 0] = 0
    id2reg = {s_["id"]: s_["region"] for s_ in f["J"]["spaces"] if s_["id"]}
    ndoors = Counter(c for d in f["J"]["doors"] for c in d["connects"])
    for d in f["J"]["doors"]:
        if not d.get("entrance"):
            continue
        cx_, cy_ = int(round(d["at"][0] / FT_M / WCELL + f["sx"])), int(round(d["at"][1] / FT_M / WCELL + f["sy"]))
        inside = [c for c in d["connects"] if c != "outdoors"]
        sp_ = f["by_region"].get(id2reg.get(inside[0], int(inside[0][1:]) if inside[0][1:].isdigit() and inside[0][0] == "S" else -1)) if inside else None
        if sp_ and sp_["type"] in PRIVATE and ndoors[inside[0]] >= 2:
            # an outside door of a private room that also has an inside door: not a way through
            cv2.circle(f["outm"], (cx_, cy_), int(3.0 / WCELL), 0, -1)
            continue
        cv2.circle(f["walk"], (cx_, cy_), int(2.0 / WCELL), 1, -1)       # the doorway itself
        n_ext += 1
    f["walk"] |= f["outm"]
apply_walls()
log(f"outdoors: {n_ext} exterior doors on level {GROUND} open onto a walkable outdoor area")

# --------------------------------------------------------------------------- #
# 4. Reachability over the whole building
# --------------------------------------------------------------------------- #
comp = []
for f in F:
    n, lab = cv2.connectedComponents(f["walk"], connectivity=4)
    comp.append(lab)
parent = {}
for s in shafts:
    st = s["stops"]
    for a, b in zip(st, st[1:]):
        if b[0] - a[0] == 1 or s["kind"] == "elevator":       # an elevator can pass floors it doesn't stop at
            parent[find((a[0], int(comp[a[0]][a[2], a[1]])))] = find((b[0], int(comp[b[0]][b[2], b[1]])))
net = Counter()
for i, f in enumerate(F):
    for s in f["spaces"]:
        if s["anchor"] and s["id"]:
            s["net"] = find((i, int(comp[i][s["anchor"][1], s["anchor"][0]])))
            net[s["net"]] += 1
main = net.most_common(1)[0][0]
group_no = {n_: k_ for k_, (n_, _) in enumerate(net.most_common())}     # 0 = the main network, then by size
for i, f in enumerate(F):
    for s in f["spaces"]:
        s["reachable"] = bool(s["anchor"]) and find((i, int(comp[i][s["anchor"][1], s["anchor"][0]]))) == main
        s["group"] = group_no.get(find((i, int(comp[i][s["anchor"][1], s["anchor"][0]]))), -1) if s["anchor"] else -1
    rooms = [s for s in f["spaces"] if s["id"]]
    f["n_rooms"] = len(rooms)
    f["n_reach"] = sum(s["reachable"] for s in rooms)
    log(f"floor {f['key']:>2}: {f['n_rooms']:3d} labeled spaces, {f['n_reach']:3d} reachable in the main network, "
        f"{f.get('n_inferred', 0)} numbers filled in, {len(f['J']['doors'])} doors, {len(f['J']['issues'])} parser issues")
    miss = [s["id"] for s in rooms if not s["reachable"]]
    if miss:
        log("      not reachable: " + ", ".join(sorted(miss)))

# --------------------------------------------------------------------------- #
# 5. Export
# --------------------------------------------------------------------------- #
def b64(arr):
    return base64.b64encode(gzip.compress(arr.tobytes(), 9)).decode()

# Keep only the part of the grid the building uses (plus room to walk around it outside):
# sheet notes, scale bars and empty paper would otherwise cost memory on every floor.
PAD = int(30 / WCELL)
used = np.zeros((H, W), bool)
for f in F:
    used |= np.isin(f["reg"], [s["region"] for s in f["spaces"] if s["id"] or s["reachable"]])
uy, ux = np.nonzero(used)
cx0, cy0 = max(0, int(ux.min()) - PAD), max(0, int(uy.min()) - PAD)
cx1, cy1 = min(W, int(ux.max()) + PAD + 1), min(H, int(uy.max()) + PAD + 1)
CW, CH = cx1 - cx0, cy1 - cy0
log(f"routing grid {CW} x {CH} cells per floor (cropped from {W} x {H})")

out_levels = []
for i, f in enumerate(F):
    walk = f["walk"]
    dt = cv2.distanceTransform(walk, cv2.DIST_L2, 3)
    cost = 10 * (1 + 2.0 / (dt + 0.5))
    priv = np.isin(f["reg"], [s["region"] for s in f["spaces"] if s["type"] in PRIVATE])
    # low 7 bits: cost x10 (higher near walls); high bit: inside a private space
    cost = np.clip(np.round(cost), 10, 120).astype(np.uint8) | np.where(priv, 128, 0).astype(np.uint8)
    cost = np.where(walk > 0, cost, 0).astype(np.uint8)
    cost[(f["outm"] > 0) & (walk > 0)] = 127          # 127 marks an outdoor cell
    cost = np.ascontiguousarray(cost[cy0:cy1, cx0:cx1])
    cv2.imwrite(f"floors/{PREFIX}_final_walkable_{f['key']}.png", np.where(cost == 127, 128, np.where(cost > 0, 255, 0)).astype(np.uint8))
    # line work in 1/8 ft units, common frame
    L = np.array(f["D"]["linework"], np.float64).reshape(-1, 4)
    ox = f["off"][0] - x0 - cx0 * WCELL; oy = f["off"][1] - y0 - cy0 * WCELL
    Q = np.empty_like(L)
    Q[:, [0, 2]] = (L[:, [0, 2]] * f["k"] + ox) * 8
    Q[:, [1, 3]] = (L[:, [1, 3]] * f["k"] + oy) * 8
    inside = ((Q[:, [0, 2]].max(1) >= 0) & (Q[:, [0, 2]].min(1) <= CW * WCELL * 8) &
              (Q[:, [1, 3]].max(1) >= 0) & (Q[:, [1, 3]].min(1) <= CH * WCELL * 8))
    Q = np.round(np.clip(Q[inside], -32000, 32000)).astype(np.int16)
    Q = Q[(Q[:, 0] != Q[:, 2]) | (Q[:, 1] != Q[:, 3])]
    Q = np.unique(Q, axis=0)
    spaces, extra = [], []       # extra: spaces the page leaves out, kept for the review editor
    for s in f["spaces"]:
        a = s["anchor"]
        if a and not (cx0 <= a[0] < cx1 and cy0 <= a[1] < cy1):
            a = None
        rec = {"id": s["id"], "t": s["type"], "u": s["use"],
               "p": [int(round(v - (cx0, cy0)[n % 2])) for n, v in enumerate(v_ for xy in s["poly"] for v_ in xy)],
               "a": [a[0] - cx0, a[1] - cy0] if a else None,
               "l": [round(s["label"][0] - cx0, 1), round(s["label"][1] - cy0, 1)],
               "ok": s["reachable"] and a is not None, "inf": s["inferred"], "sq": round(s["area"])}
        if s["group"] > 0:
            rec["g"] = s["group"]           # which cut-off part of the building it belongs to (the editor groups by this)
        if s["locked"]:
            rec["lk"] = True
        if s.get("bad_id"):
            rec["bad"] = s["bad_id"]
        skip = s["type"] == "outdoor?" or (not s["id"] and not s["reachable"] and s["type"] not in ("attached",))
        (extra if skip else spaces).append(rec)
    sc = f["J"]["scale"]
    ac = sc.get("area_check") or {}
    to_c = lambda at: [round(at[0] / FT_M / WCELL + f["sx"] - cx0, 1), round(at[1] / FT_M / WCELL + f["sy"] - cy0, 1)]
    out_levels.append({"key": f["key"], "name": f["name"], "page": f["page"],
                       "stats": {"rooms": f["n_rooms"], "reachable": f["n_reach"], "filled": f.get("n_inferred", 0),
                                 "doors": len(f["J"]["doors"]), "issues": len(f["J"]["issues"]),
                                 "align": f.get("align_overlap")},
                       "cost": b64(cost), "lines": b64(Q), "nlines": int(len(Q)), "spaces": spaces,
                       # for the review editor: PDF point = cell * s + (tx, ty)
                       "tf": {"s": WCELL / f["k"], "tx": f["roi"][0] + (cx0 - f["sx"]) * WCELL / f["k"],
                              "ty": f["roi"][1] + (cy0 - f["sy"]) * WCELL / f["k"]},
                       "scale": {"ft_per_pt": round(f["k"], 5), "stated": sc.get("stated"),
                                 "area_ratio": ac.get("median_measured_over_label"), "area_rooms": ac.get("rooms_compared", 0)},
                       "extra": extra,
                       "doors": [v for d in f["J"]["doors"] for v in to_c(d["at"])],
                       "issues": [{"k": q["kind"], "m": q["message"], "at": to_c(q["at"])} for q in f["J"]["issues"]
                                  if q["kind"] == "check_label" or (q["kind"] == "area_mismatch" and q.get("severity") == "high")]})
for s in shafts:
    s["stops"] = [[st[0], st[1] - cx0, st[2] - cy0, st[3]] for st in s["stops"]]

# --------------------------------------------------------------------------- #
# 6. Example routes for the page's "Try a route" buttons: [label, from, to, step-free, stay indoors]
# --------------------------------------------------------------------------- #
def pick(lv, far_from=None):
    """A reachable ordinary room on level lv: the one farthest from far_from, else one near the middle."""
    c = [s for s in F[lv]["spaces"] if s["id"] and s["reachable"] and s["type"] == "room" and s["anchor"] and not s["inferred"]
         and cx0 <= s["anchor"][0] < cx1 and cy0 <= s["anchor"][1] < cy1]
    c.sort(key=lambda s: s["id"])
    if not c:
        return None
    if far_from:
        return max(c, key=lambda s: (s["cx"] - far_from["cx"]) ** 2 + (s["cy"] - far_from["cy"]) ** 2)
    return c[len(c) // 3]

examples = []
ex_file = Path(f"examples_{PREFIX}.json")
if ex_file.exists():
    examples = json.loads(ex_file.read_text())          # hand-picked routes, same format
else:
    with_rooms = [i for i in range(len(F)) if pick(i)]
    gi = keys.index(GROUND) if keys.index(GROUND) in with_rooms else (with_rooms[0] if with_rooms else None)
    if gi is not None:
        a = pick(gi); b = pick(gi, a)
        if b and b is not a:
            examples.append([f"Across {F[gi]['name'].lower()}", a["id"], b["id"], False, False])
        top = with_rooms[-1]
        if top != gi:
            examples.append([f"{F[gi]['name']} to {F[top]['name'].lower()}", a["id"], pick(top, a)["id"], False, False])
        lifts = [s for s in shafts if s["kind"] == "elevator"]
        if lifts:
            served = sorted({st[0] for s in lifts for st in s["stops"]} & set(with_rooms))
            if len(served) >= 2:
                lo, hi = served[0], served[len(served) // 2] if len(served) > 2 else served[-1]
                examples.append([f"Step-free to {F[hi]['name'].lower()}", pick(lo)["id"], pick(hi, pick(lo))["id"], True, False])
        if with_rooms[0] != gi and len(with_rooms) > 2:
            lo, mid = with_rooms[0], with_rooms[len(with_rooms) // 2]
            if mid not in (lo, top):
                examples.append([f"{F[lo]['name']} to {F[mid]['name'].lower()}", pick(lo)["id"], pick(mid, pick(lo))["id"], False, False])

scales = sorted({f["J"]["scale"].get("stated") or f"{f['k']:.4f} ft/pt" for f in F})
building = {"id": PREFIX, "name": NAME, "source": f"{F[0]['J']['source']['file']} (UT Austin space plans), scale {' and '.join(scales)}",
            "cell_ft": WCELL, "W": CW, "H": CH, "levels": out_levels, "shafts": shafts, "examples": examples,
            "edits": [edit_report[e.get("n")] for e in EDITS if e.get("n") in edit_report],
            "checks": {"stack_rule_pairs": total, "stack_rule_agree": agree,
                       "numbers_filled": len(inferred), "open_boundaries": n_open, "exterior_doors": n_ext, "ground": GROUND, "assumed_openings": n_assumed, "stair_links": len(links), "elevator_links": n_elev_links}}
out = Path(args.out)
out.mkdir(exist_ok=True)
(out / f"{PREFIX}.json").write_text(json.dumps(building, separators=(",", ":")))
log(f"wrote {out}/{PREFIX}.json ({(out / f'{PREFIX}.json').stat().st_size/1e6:.2f} MB)")

# the page's list of buildings
idx_file = out / "buildings.json"
idx = json.loads(idx_file.read_text()) if idx_file.exists() else []
idx = [b for b in idx if b["id"] != PREFIX] + [{"id": PREFIX, "name": NAME, "floors": len(out_levels),
                                                 "rooms": sum(f["n_reach"] for f in F)}]
idx.sort(key=lambda b: b["name"])
idx_file.write_text(json.dumps(idx, indent=1))
if Path("demo_template.html").exists():
    (out / "index.html").write_text(Path("demo_template.html").read_text())      # keep the page current
log(f"listed in {idx_file} ({len(idx)} building{'s' if len(idx) != 1 else ''}). Open {out}/index.html through a local server to see it.")
