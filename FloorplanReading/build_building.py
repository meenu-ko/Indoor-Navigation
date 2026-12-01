#!/usr/bin/env python3
"""
build_building.py: join per-floor parses into one routable building.

  1. Align every floor to a common frame (wall cross-correlation, checked
     against stair and elevator positions).
  2. Fill room numbers the OCR missed from the floor above or below
     (rooms stack: 2213 sits over 1213).
  3. Link stairwells and elevators that stack across floors into shafts.
  4. Check which rooms can be reached from the main network.
  5. Write building.json for the demo page.

Run run_floor.py for every page first; this reads floors/<prefix>_p<N>.json/.pkl.
"""
import base64, gzip, json, pickle, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PREFIX = "adh"
NAME = "Almetris Duren Residence Hall"
LEVELS = [(1, "B", "Basement"), (2, "1", "Floor 1"), (3, "2", "Floor 2"), (4, "3", "Floor 3"),
          (5, "4", "Floor 4"), (6, "5", "Floor 5"), (7, "6", "Floor 6"), (8, "7", "Floor 7"),
          (9, "7M", "Floor 7 mezzanine")]
GROUND = "1"     # level whose exterior doors open at grade; people may walk outside there
FT_M = 0.3048
CELL = 0.25      # parser segmentation grid, ft
WCELL = 0.5      # routing grid, ft
PRIVATE = {"room", "attached", "unknown", "mechanical", "service", "janitor", "restroom"}

log = print
F = []
for page, key, name in LEVELS:
    jp = Path(f"floors/{PREFIX}_p{page}.json")
    if not jp.exists():
        continue
    J = json.loads(jp.read_text())
    D = pickle.load(open(f"floors/{PREFIX}_p{page}.pkl", "rb"))
    F.append({"page": page, "key": key, "name": name, "J": J, "D": D, "k": D["k"], "roi": D["roi"]})
k = F[0]["k"]

# --------------------------------------------------------------------------- #
# 1. Alignment: floor i gets an offset (pt) into the frame of the first floor
# --------------------------------------------------------------------------- #

def page_raster(f, res_ft):
    """Wall mask in page coordinates at res_ft per cell."""
    w = f["D"]["walls"]
    step = int(round(res_ft / CELL))
    h2, w2 = w.shape[0] // step, w.shape[1] // step
    small = w[:h2 * step, :w2 * step].reshape(h2, step, w2, step).max(axis=(1, 3))
    ox, oy = int(round(f["roi"][0] * k / res_ft)), int(round(f["roi"][1] * k / res_ft))
    return small, ox, oy


def align(a, b):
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
    # sheets of one building are drawn at nearly the same spot: look within +-25 ft
    lim = 25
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
    if frac < 0.6:
        # weak wall match (very different floor): trust elevator labels if both floors have them
        def epos(f):
            out = {}
            for s_ in f["J"]["spaces"]:
                m = re.fullmatch(r"E(\d{1,2})\.\w+", s_["id"] or "")
                if m:
                    out[m.group(1)] = (f["roi"][0] * k + s_["label_at"][0] / FT_M, f["roi"][1] * k + s_["label_at"][1] / FT_M)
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
x0 = min(f["roi"][0] * k + f["off"][0] for f in F)
y0 = min(f["roi"][1] * k + f["off"][1] for f in F)
x1 = max(f["roi"][0] * k + f["off"][0] + f["D"]["walk"].shape[1] * WCELL for f in F)
y1 = max(f["roi"][1] * k + f["off"][1] + f["D"]["walk"].shape[0] * WCELL for f in F)
W, H = int((x1 - x0) / WCELL) + 2, int((y1 - y0) / WCELL) + 2
log(f"common grid {W} x {H} cells of {WCELL} ft")

for f in F:
    D = f["D"]
    f["sx"] = int(round((f["roi"][0] * k + f["off"][0] - x0) / WCELL))
    f["sy"] = int(round((f["roi"][1] * k + f["off"][1] - y0) / WCELL))
    h, w = D["walk"].shape
    walk = np.zeros((H, W), np.uint8); walk[f["sy"]:f["sy"] + h, f["sx"]:f["sx"] + w] = D["walk"]
    regs = cv2.resize(D["reg"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    reg = np.zeros((H, W), np.int32); reg[f["sy"]:f["sy"] + h, f["sx"]:f["sx"] + w] = regs
    f["walk"], f["reg"] = walk, reg
    f["reg4"], f["walls4"] = D["reg"], D["walls"]
    f["lead"] = (f["J"].get("room_id_pattern") or {}).get("lead") or ""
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
              "attached_to": s.get("attached_to")}
        f["spaces"].append(sp)
    f["by_region"] = {s["region"]: s for s in f["spaces"]}

# --------------------------------------------------------------------------- #
# 2. Fill missing or implausible room numbers from neighbouring floors
# --------------------------------------------------------------------------- #

for f in F:
    for s_ in f["spaces"]:
        if s_["type"] == "elevator" and not re.fullmatch(r"E\d{1,2}\.\w+", s_["id"] or ""):
            s_["type"] = "service" if s_["id"] else "unknown"

CIRC = ("corridor", "lobby")
E_RE = re.compile(r"E(\d{1,2})\.(\w+)")


def valid_id(f, rid):
    if not rid:
        return False
    m = E_RE.fullmatch(rid)
    if m:
        return m.group(2) == f["key"] or not f["key"].isdigit()
    return bool(f["lead"]) and rid.startswith(f["lead"]) and bool(re.fullmatch(r"\d{3,4}[A-Z]{0,3}", rid))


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
    suf = re.sub(r"^\d+", "", rid)
    return {"HL": "corridor", "EL": "lobby", "L": "lobby", "SW": "stairs"}.get(suf, fallback)


# how often does the room above carry the same number (floor digit aside)?
agree = total = 0
for i in range(len(F) - 1):
    a_, b_ = F[i], F[i + 1]
    if not (a_["lead"] and b_["lead"]):
        continue
    for s_ in a_["spaces"]:
        if not valid_id(a_, s_["id"]) or s_["id"].startswith("E"):
            continue
        t, iou, _ = best_match(a_, s_, b_)
        if t and iou >= 0.55 and valid_id(b_, t["id"]) and not t["id"].startswith("E"):
            total += 1
            agree += s_["id"][len(a_["lead"]):] == t["id"][len(b_["lead"]):]
log(f"stacking rule (same room number above and below, floor digit aside): holds for {agree}/{total} room pairs")

suffixes = Counter()
for f in F:
    for s_ in f["spaces"]:
        if valid_id(f, s_["id"]) and not s_["id"].startswith("E"):
            suffixes[s_["id"][len(f["lead"]):]] += 1

inferred = []
for i, f in enumerate(F):
    have = {s_["id"] for s_ in f["spaces"] if valid_id(f, s_["id"])}
    for s_ in f["spaces"]:
        if s_["type"] in ("attached", "shaft") or s_["area"] < 30:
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
            elif f["lead"] and (iou >= 0.55 or (t["type"] in CIRC and share >= 0.7 and 0.4 < s_["mask_n"] / t["mask_n"] < 2.5)
                                or (t["id"].endswith("SW") and share >= 0.6)):
                votes[(f["lead"] + t["id"][len(F[j]["lead"]):], t["type"], t["use"])] += wgt
        top = votes.most_common(1)[0] if votes else None
        new = None
        if valid_id(f, cur):
            # a truncated read ("5200H") completed from the floors around it
            if top and top[1] >= 2 and top[0][0].startswith(cur) and re.sub(r"^\d+", "", top[0][0]) in ("HL", "EL", "SW") \
                    and re.sub(r"^\d+", "", cur) != re.sub(r"^\d+", "", top[0][0]):
                new = top[0]
        elif cur and f["lead"] and re.fullmatch(r"\d{4}[A-Z]{0,3}", cur) and cur[1:] in suffixes \
                and not (top and top[1] >= 3 and top[0][0] != f["lead"] + cur[1:]):
            # right shape, wrong floor digit: the reader confused the first digit
            rid = f["lead"] + cur[1:]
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
        rid = s_["id"] or ""
        if re.fullmatch(r"\d{4}SW[A-Z]", rid) and rid[:-1] not in have:
            rid = s_["id"] = rid[:-1]               # "UP"/"DN" stair notes glued to the label
        if re.fullmatch(r"\d{4}H", rid) and rid + "L" not in have:
            rid = s_["id"] = rid + "L"
        if E_RE.fullmatch(rid):
            s_["type"] = "elevator"
        elif rid.endswith("SW"):
            s_["type"] = "stairs"
        elif rid.endswith("HL") and valid_id(f, rid):
            s_["type"] = "corridor"
        elif rid.endswith("EL") and valid_id(f, rid):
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
        if s_.get("was_outdoor") and s_["type"] != "outdoor?":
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

# Elevators: doors slide, so no swing is drawn, and the car is often full of label ink.
# Cluster labeled cars by position into shafts, give every floor between a shaft's
# lowest and highest stop a stop of its own, and link each to the nearest hallway.
cars = []
for i, f in enumerate(F):
    for s_ in f["spaces"]:
        m = E_RE.fullmatch(s_["id"] or "")
        if m:
            cars.append((i, s_["cx"], s_["cy"], m.group(1), s_))
clusters = []
for c in cars:
    for cl in clusters:
        if abs(np.mean([q[1] for q in cl]) - c[1]) < 12 and abs(np.mean([q[2] for q in cl]) - c[2]) < 12:
            cl.append(c); break
    else:
        clusters.append([c])
elev_shafts = []
for cl in clusters:
    lvls = sorted({c[0] for c in cl})
    if len(lvls) < 2:
        continue
    mx_, my_ = float(np.mean([c[1] for c in cl])), float(np.mean([c[2] for c in cl]))
    num = Counter(c[3] for c in cl).most_common(1)[0][0]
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
            here[0][4]["id"] = f"E{num}.{f['key']}"
        stops.append([lv, ex, ey, here[0][4]["id"] if here else f"E{num}.{f['key']}"])
    if len(stops) >= 2:
        elev_shafts.append({"kind": "elevator", "name": f"Elevator {num}", "stops": stops})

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
            for r, n in hit.most_common(4):
                t = b["by_region"].get(r)
                if not t or not t["anchor"]:
                    continue
                if n / min(s["mask_n"], t["mask_n"]) < 0.4:
                    continue
                if t["type"] == kind:
                    best = t; break
                # same footprint, but the parser didn't recognise it on that floor
                if t["type"] in ("unknown", "room") and not valid_id(b, t["id"]) and 0.6 < s["mask_n"] / t["mask_n"] < 1.6:
                    t["type"] = kind; promoted.append((b["key"], kind)); best = t; break
            if best:
                links.append((kind, i, s, i + 1, best))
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
    suf = Counter(m_.group(1) for m_ in (re.match(r"\d(\d{2,3})M?SW", i_) for i_ in ids) if m_)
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
        if b[0] - a[0] == 1:
            parent[find((a[0], int(comp[a[0]][a[2], a[1]])))] = find((b[0], int(comp[b[0]][b[2], b[1]])))
net = Counter()
for i, f in enumerate(F):
    for s in f["spaces"]:
        if s["anchor"] and s["id"]:
            s["net"] = find((i, int(comp[i][s["anchor"][1], s["anchor"][0]])))
            net[s["net"]] += 1
main = net.most_common(1)[0][0]
for i, f in enumerate(F):
    for s in f["spaces"]:
        s["reachable"] = bool(s["anchor"]) and find((i, int(comp[i][s["anchor"][1], s["anchor"][0]]))) == main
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
    cv2.imwrite(f"floors/final_walkable_{f['key']}.png", np.where(cost == 127, 128, np.where(cost > 0, 255, 0)).astype(np.uint8))
    # line work in 1/8 ft units, common frame
    L = np.array(f["D"]["linework"], np.float64).reshape(-1, 4)
    ox = (f["off"][0] - x0) ; oy = (f["off"][1] - y0)
    Q = np.empty_like(L)
    Q[:, [0, 2]] = (L[:, [0, 2]] * k + ox) * 8
    Q[:, [1, 3]] = (L[:, [1, 3]] * k + oy) * 8
    Q = np.round(Q).astype(np.int16)
    Q = Q[(Q[:, 0] != Q[:, 2]) | (Q[:, 1] != Q[:, 3])]
    Q = np.unique(Q, axis=0)
    spaces = []
    for s in f["spaces"]:
        if s["type"] == "outdoor?" or (not s["id"] and not s["reachable"] and s["type"] not in ("attached",)):
            continue
        spaces.append({"id": s["id"], "t": s["type"], "u": s["use"],
                       "p": [int(round(v)) for xy in s["poly"] for v in xy],
                       "a": list(s["anchor"]) if s["anchor"] else None,
                       "l": [round(s["label"][0], 1), round(s["label"][1], 1)],
                       "ok": s["reachable"], "inf": s["inferred"], "sq": round(s["area"])})
    out_levels.append({"key": f["key"], "name": f["name"], "page": f["page"],
                       "stats": {"rooms": f["n_rooms"], "reachable": f["n_reach"], "filled": f.get("n_inferred", 0),
                                 "doors": len(f["J"]["doors"]), "issues": len(f["J"]["issues"]),
                                 "align": f.get("align_overlap")},
                       "cost": b64(cost), "lines": b64(Q), "nlines": int(len(Q)), "spaces": spaces})

building = {"name": NAME, "source": "ADH.pdf (UT Austin space plans), scale 1/32in = 1ft",
            "cell_ft": WCELL, "W": W, "H": H, "levels": out_levels, "shafts": shafts,
            "checks": {"stack_rule_pairs": total, "stack_rule_agree": agree,
                       "numbers_filled": len(inferred), "open_boundaries": n_open, "exterior_doors": n_ext, "ground": GROUND, "assumed_openings": n_assumed, "stair_links": len(links), "elevator_links": n_elev_links}}
Path("demo").mkdir(exist_ok=True)
Path("demo/building.json").write_text(json.dumps(building, separators=(",", ":")))
log(f"wrote demo/building.json ({Path('demo/building.json').stat().st_size/1e6:.2f} MB)")
