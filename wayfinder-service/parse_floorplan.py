#!/usr/bin/env python3
"""
parse_floorplan.py: turn one page of a vector (CAD-exported) floorplan PDF
into a navigable map: walls, doors, rooms with labels and types, stairs,
a walkable grid, a room/door graph, and a list of issues for human review.

Usage:
    python parse_floorplan.py ADH.pdf --page 2 --scale "1/32in=1ft" --out out/
    python parse_floorplan.py JSW.pdf --page 2 --scale "1in=50ft" --out out/

If --scale is left out, it is estimated from door-swing sizes and refined with
the square-footage labels printed in the rooms, when the plan has them.

Output (in --out):
    <name>.json          the map, in meters (x right, y down, plan north up)
    <name>_overlay.png   everything the parser found, drawn over the plan
    <name>_walkable.png  walkable grid (white = walkable), 0.5 ft per pixel

Rough version. Known gaps: vector PDFs only (scans need a raster path),
north-up plans only, one floor per run.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
import pytesseract

FT_TO_M = 0.3048
DEBUG = {}
CELL = 0.25          # ft per cell for segmentation
WALK_CELL = 0.5      # ft per cell for the walkable grid
CLEARANCE = 0.6      # ft kept clear of walls when walking

# Space-use codes printed on many US campus plans (FICM). Non-assignable
# areas use letters: WWW circulation, XXX building service, YYY mechanical.
FICM_CODES = {
    "WWW": "circulation", "XXX": "building service", "YYY": "mechanical",
    "1": "classroom", "2": "lab", "3": "office", "4": "study", "5": "special use",
    "6": "general use", "7": "support", "8": "health care", "9": "residential",
}
FICM_DETAIL = {
    "610": "assembly", "620": "exhibition", "630": "food facility", "650": "lounge",
    "660": "merchandising", "670": "recreation", "680": "meeting room",
    "710": "telecom", "720": "shop", "730": "storage", "750": "central service",
    "910": "bedroom", "919": "restroom", "920": "bedroom", "935": "residential service",
    "950": "apartment", "310": "office", "315": "office service", "350": "conference",
    "410": "study room",
}

# Digit look-alikes that OCR returns for CAD stroke fonts.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "T": "1", "J": "1",
            "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4"}


# --------------------------------------------------------------------------- #
# 1. Vector primitives
# --------------------------------------------------------------------------- #

@dataclass
class Path_:
    segs: list                      # [(x1,y1,x2,y2)] in pt
    pts: np.ndarray                 # sampled points, pt
    bbox: tuple                     # (x0,y0,x1,y1) pt
    curved: bool
    filled: bool
    role: str = "wall"              # wall | text | door | leaf | tread | xsym | fill
    cpts: np.ndarray = None         # sampled points of the curved parts only


def bez(p0, c1, c2, p3, n=10):
    t = np.linspace(0, 1, n)[:, None]
    P = np.array([[p.x, p.y] for p in (p0, c1, c2, p3)])
    return ((1 - t) ** 3) * P[0] + 3 * ((1 - t) ** 2) * t * P[1] + 3 * (1 - t) * t * t * P[2] + t ** 3 * P[3]


def load_paths(page) -> list[Path_]:
    out = []
    for g in page.get_drawings():
        segs, pts, cpts, curved = [], [], [], False
        for it in g["items"]:
            k = it[0]
            if k == "l":
                a, b = it[1], it[2]
                segs.append((a.x, a.y, b.x, b.y)); pts += [(a.x, a.y), (b.x, b.y)]
            elif k == "c":
                curved = True
                P = bez(*it[1:])
                for i in range(len(P) - 1):
                    segs.append((*P[i], *P[i + 1]))
                pts += [tuple(p) for p in P]
                cpts += [tuple(p) for p in P]
            elif k == "re":
                r = it[1]
                c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                for i in range(4):
                    segs.append((*c[i], *c[(i + 1) % 4]))
                pts += c
            elif k == "qu":
                q = it[1]
                c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
                for i in range(4):
                    segs.append((*c[i], *c[(i + 1) % 4]))
                pts += c
        if not pts:
            continue
        P = np.array(pts, float)
        out.append(Path_(segs, P, (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()),
                         curved, g["type"] in ("f", "fs") and g.get("fill") is not None,
                         cpts=np.array(cpts, float) if len(cpts) >= 6 else None))
    return out


def fit_circle(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    s, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = s[:2]
    r = math.sqrt(max(s[2] + cx * cx + cy * cy, 1e-9))
    res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r).max()
    ang = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
    return cx, cy, r, res, math.degrees(ang.max() - ang.min())


# --------------------------------------------------------------------------- #
# 2. Scale
# --------------------------------------------------------------------------- #

def parse_scale(s: str) -> float:
    """'1/32in=1ft' or '1in=50ft' -> feet per PDF point."""
    m = re.fullmatch(r"\s*([\d.]+)\s*ft/pt\s*", s)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"\s*([\d./]+)\s*(?:in|\")\s*=\s*([\d.]+)\s*(?:ft|')\s*", s)
    if not m:
        sys.exit(f"Can't read --scale {s!r}. Use a form like 1/32in=1ft or 1in=50ft.")
    paper_in = eval(m.group(1), {"__builtins__": {}})  # simple fraction
    return float(m.group(2)) / (paper_in * 72.0)


# --------------------------------------------------------------------------- #
# 3. Doors, stairs, X symbols, text
# --------------------------------------------------------------------------- #

@dataclass
class Door:
    hinge: tuple
    r: float                      # pt
    ends: list                    # two arc endpoints (pt)
    closed_end: tuple | None = None
    leaf_end: tuple | None = None
    double_with: int | None = None
    entrance: bool = False
    sides: list = field(default_factory=list)


def find_door_arcs(paths, k):
    """Quarter-circle swings with a door-sized radius (2-4.5 ft)."""
    doors = []
    semis = []
    for p in paths:
        if len(p.pts) < 6 or p.filled or p.role != "wall":
            continue
        cx, cy, r, res, sweep = fit_circle(p.pts)
        apts = p.pts
        if res >= 0.15 * r and p.cpts is not None and len(p.pts) - len(p.cpts) <= 8:
            # the arc and its leaf drawn as one path: fit the curved part by itself
            cx, cy, r, res, sweep = fit_circle(p.cpts)
            apts = p.cpts
        known = None
        if not (res < 0.15 * r and 70 <= sweep <= 110):
            # a leaf and its swing drawn as one polyline: hinge -> leaf end -> ... -> closed end
            q = p.pts[np.r_[True, np.abs(np.diff(p.pts, axis=0)).sum(1) > 1e-6]]
            for cand, hp in ((q[1:], q[0]), (q[:-1][::-1], q[-1])):
                if len(cand) < 5:
                    continue
                c2 = fit_circle(cand)
                if (c2[3] < 0.05 * c2[2] and 70 <= c2[4] <= 110
                        and math.hypot(hp[0] - c2[0], hp[1] - c2[1]) < 0.2 * c2[2]):
                    cx, cy, r, res, sweep = c2
                    apts = cand
                    known = (tuple(cand[0]), tuple(cand[-1]))
                    break
        rft = r * k
        if res < 0.05 * r and 1.0 <= rft <= 5.0 and 165 <= sweep <= 195:
            # a half circle standing on an opening: double-acting doors. The opening is the chord.
            ang = np.unwrap(np.arctan2(apts[:, 1] - cy, apts[:, 0] - cx))
            e0 = (cx + r * math.cos(ang.min()), cy + r * math.sin(ang.min()))
            e1 = (cx + r * math.cos(ang.max()), cy + r * math.sin(ang.max()))
            d = Door(e0, 2 * r, [e1, e1], closed_end=e1, leaf_end=e1)
            p.role = "door"
            semis.append(d)
            continue
        if res < 0.15 * r and 2.0 <= rft <= 4.5 and 70 <= sweep <= 110:
            ang = np.arctan2(apts[:, 1] - cy, apts[:, 0] - cx)
            ang = np.unwrap(ang)
            i0, i1 = int(ang.argmin()), int(ang.argmax())
            e0 = (cx + r * math.cos(ang[i0]), cy + r * math.sin(ang[i0]))
            e1 = (cx + r * math.cos(ang[i1]), cy + r * math.sin(ang[i1]))
            d = Door((cx, cy), r, [e0, e1])
            if known:
                d.leaf_end, d.closed_end = known
                d.ends = [known[0], known[1]]
            doors.append((p, d))
    # arcs that share a center with another arc of similar size are pieces of a circle
    # (seals, columns, round tables), not door swings
    keep = []
    for i, (p, d) in enumerate(doors):
        twin = any(j != i and math.hypot(d.hinge[0] - e.hinge[0], d.hinge[1] - e.hinge[1]) * k < 0.3
                   and abs(d.r - e.r) < 0.1 * d.r for j, (_, e) in enumerate(doors))
        if not twin:
            p.role = "door"
            keep.append(d)
    return keep + semis


def attach_leaves(doors, paths):
    """The open leaf is a straight line from the hinge to one arc end. The other end is
    where the door sits when closed, i.e. the far side of the opening."""
    segs = [(i, s) for i, p in enumerate(paths) if p.role in ("wall", "door") for s in p.segs]
    if not segs:
        return
    S = np.array([s for _, s in segs])
    for d in doors:
        if d.closed_end is not None:
            continue
        hx, hy = d.hinge
        tol = 0.2 * d.r
        best = None
        for j, (x1, y1, x2, y2) in enumerate(S):
            for (ax, ay, bx, by) in ((x1, y1, x2, y2), (x2, y2, x1, y1)):
                if math.hypot(ax - hx, ay - hy) > tol:
                    continue
                for ei, (ex, ey) in enumerate(d.ends):
                    if math.hypot(bx - ex, by - ey) < tol:
                        best = (j, ei)
        if best is not None:
            j, ei = best
            d.leaf_end = d.ends[ei]
            d.closed_end = d.ends[1 - ei]
            # mark the whole path that holds this segment as a leaf if it is just the leaf
            pi = segs[j][0]
            if len(paths[pi].segs) <= 2 and paths[pi].role == "wall":
                paths[pi].role = "leaf"


def find_stair_treads(paths, k):
    """Flights of 5+ parallel, equal-length, evenly spaced lines (0.6-1.4 ft apart)."""
    flights = []
    for orient in ("h", "v"):
        buckets = defaultdict(list)
        for pi, p in enumerate(paths):
            if p.role != "wall":
                continue
            for s in p.segs:
                x1, y1, x2, y2 = s
                L = math.hypot(x2 - x1, y2 - y1) * k
                if not 2.5 <= L <= 8:
                    continue
                if orient == "h" and abs(y2 - y1) * k < 0.05:
                    a, b = sorted((x1, x2)); buckets[(round(a * k / 0.4), round(b * k / 0.4))].append((y1, pi, s))
                if orient == "v" and abs(x2 - x1) * k < 0.05:
                    a, b = sorted((y1, y2)); buckets[(round(a * k / 0.4), round(b * k / 0.4))].append((x1, pi, s))
        for key, items in buckets.items():
            items.sort()
            run = [items[0]]
            for it in items[1:] + [None]:
                if it is not None and 0.6 <= (it[0] - run[-1][0]) * k <= 1.4:
                    run.append(it)
                    continue
                if len(run) >= 5:
                    for _, pi, s in run:
                        paths[pi].role = "tread" if len(paths[pi].segs) <= 2 else paths[pi].role
                    xs = [c for _, _, s in run for c in (s[0], s[2])]
                    ys = [c for _, _, s in run for c in (s[1], s[3])]
                    flights.append({"bbox": (min(xs), min(ys), max(xs), max(ys)), "treads": len(run),
                                    "segs": [s for _, _, s in run]})
                if it is not None:
                    run = [it]
    return flights


def find_x_symbols(paths, k):
    """Two crossing diagonals of the same box: shafts, elevators, open-to-below."""
    diag = []
    for pi, p in enumerate(paths):
        if p.role != "wall":
            continue
        for s in p.segs:
            x1, y1, x2, y2 = s
            dx, dy = abs(x2 - x1) * k, abs(y2 - y1) * k
            if math.hypot(dx, dy) >= 3 and dx > 0.5 and dy > 0.5:
                slope = 1 if (x2 - x1) * (y2 - y1) > 0 else -1
                diag.append((pi, s, ((x1 + x2) / 2, (y1 + y2) / 2), dx, dy, slope))
    xs, used = [], set()
    for i in range(len(diag)):
        for j in range(i + 1, len(diag)):
            a, b = diag[i], diag[j]
            if a[5] == b[5]:
                continue
            L = math.hypot(a[3], a[4])
            # hand-drawn X marks are rarely exact: allow a little slop relative to size
            if (math.hypot(a[2][0] - b[2][0], a[2][1] - b[2][1]) * k < max(0.5, 0.06 * L)
                    and abs(a[3] - b[3]) < max(0.5, 0.1 * a[3]) and abs(a[4] - b[4]) < max(0.5, 0.25 * a[4])):
                xs.append({"center": ((a[2][0] + b[2][0]) / 2, (a[2][1] + b[2][1]) / 2),
                           "w_ft": a[3], "h_ft": a[4], "size_ft": min(a[3], a[4])})
                used |= {(a[0], a[1]), (b[0], b[1])}
    for pi, p in enumerate(paths):
        if p.role == "wall" and any((pi, s) in used for s in p.segs):
            rest = [s for s in p.segs if (pi, s) not in used]
            if not rest:
                p.role = "xsym"
            else:
                p.segs = rest
    return xs


def text_heights(paths, k):
    """Candidate lettering heights: the most common heights of small vertical strokes."""
    hs = []
    for p in paths:
        w, h = (p.bbox[2] - p.bbox[0]) * k, (p.bbox[3] - p.bbox[1]) * k
        if p.role == "wall" and not p.curved and len(p.segs) == 1 and w < 0.05 and 0.4 <= h <= 3:
            hs.append(h)
    if not hs:
        return [1.0]
    hist = Counter(round(h / 0.05) for h in hs)
    return [b * 0.05 for b, _ in hist.most_common(4)]


def cluster_text(paths, k, H, roi):
    """Group small strokes into text lines by drawing them and smearing sideways."""
    x0, y0 = roi[0], roi[1]
    res = 0.1  # ft per px
    Wd = int((roi[2] - roi[0]) * k / res) + 2
    Hd = int((roi[3] - roi[1]) * k / res) + 2
    m = np.zeros((Hd, Wd), np.uint8)
    cand = []
    for pi, p in enumerate(paths):
        if p.role not in ("wall",) or p.filled:
            continue
        w, h = (p.bbox[2] - p.bbox[0]) * k, (p.bbox[3] - p.bbox[1]) * k
        if max(w, h) <= 1.6 * H:
            cand.append(pi)
            for (a, b, c, d) in p.segs:
                cv2.line(m, (int((a - x0) * k / res), int((b - y0) * k / res)),
                         (int((c - x0) * k / res), int((d - y0) * k / res)), 255, 1)
    smear = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(1.1 * H / res)), 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats((smear > 0).astype(np.uint8), 8)
    groups = defaultdict(list)
    for pi in cand:
        p = paths[pi]
        cx = int(((p.bbox[0] + p.bbox[2]) / 2 - x0) * k / res)
        cy = int(((p.bbox[1] + p.bbox[3]) / 2 - y0) * k / res)
        if 0 <= cy < Hd and 0 <= cx < Wd and lab[cy, cx]:
            groups[lab[cy, cx]].append(pi)
    lines = []
    for g, members in groups.items():
        x, y, w, h, _ = st[g]
        hf, wf = h * res, w * res
        if 0.6 * H <= hf <= 1.9 * H and wf >= 1.2 * H and len(members) >= 2:
            lines.append(members)
        elif 1.9 * H < hf <= 5.5 * H and wf >= 1.2 * H and len(members) >= 4:
            # stacked lines that touch (room number over its area): split by stroke height
            cy = np.array([(paths[i].bbox[1] + paths[i].bbox[3]) / 2 for i in members]) * k
            n = int(max(2, round(hf / (1.25 * H))))
            cen = np.linspace(cy.min() + 0.5 * H, cy.max() - 0.5 * H, n)
            for _ in range(12):
                own = np.abs(cy[:, None] - cen[None, :]).argmin(1)
                cen = np.array([cy[own == j].mean() if (own == j).any() else cen[j] for j in range(n)])
            for j in range(n):
                sub = [m for m, o in zip(members, own) if o == j]
                if len(sub) < 2:
                    continue
                P = np.vstack([paths[i].pts for i in sub])
                sh, sw = (P[:, 1].max() - P[:, 1].min()) * k, (P[:, 0].max() - P[:, 0].min()) * k
                if 0.6 * H <= sh <= 1.9 * H and sw >= 1.2 * H:
                    lines.append(sub)
    return lines


OCR_CFG = "--psm 7 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ()."
NO_TESSERACT = ("Tesseract OCR can't be found, so room labels can't be read. Install it "
                "(Windows: the UB Mannheim installer), or if it is installed, set the TESSERACT_CMD "
                "environment variable to the full path of tesseract.exe and start again.")


def find_tesseract():
    """Point pytesseract at the Tesseract program, also when it is installed but not on PATH
    (the usual case on Windows). Returns its path, or None when it can't be found."""
    import os
    import shutil
    places = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract")]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramW6432"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"), os.environ.get("LOCALAPPDATA")):
        if base:
            places.append(os.path.join(base, "Tesseract-OCR", "tesseract.exe"))
    for cmd in places:
        if cmd and os.path.isfile(cmd):
            pytesseract.pytesseract.tesseract_cmd = cmd
            try:
                pytesseract.get_tesseract_version()
                return cmd
            except Exception:
                continue
    return None


def _read(img):
    if img is None or img.size == 0 or min(img.shape[:2]) < 8:
        return "", 0.0
    try:
        data = pytesseract.image_to_data(img, config=OCR_CFG, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError:
        raise                              # not a bad image: nothing at all can be read
    except Exception:
        return "", 0.0
    words = [(t, float(c)) for t, c in zip(data["text"], data["conf"]) if t.strip()]
    return "".join(t for t, _ in words), min((c for _, c in words), default=0.0)


def ocr_line(page, paths, members, k, H):
    """Read one text line twice: once drawn from its vector strokes, once rendered from
    the PDF. CAD stroke fonts trip OCR in different ways each time, so the two readings
    are compared against the building's room-number pattern later."""
    P = np.vstack([paths[i].pts for i in members])
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    # (a) vector strokes, letters ~44 px tall, 4 px pen
    scale = 44 / (H / k)
    pad = 24
    img = np.full((int((y1 - y0) * scale) + 2 * pad, int((x1 - x0) * scale) + 2 * pad), 255, np.uint8)
    for i in members:
        for (a, b, c, d) in paths[i].segs:
            cv2.line(img, (int((a - x0) * scale) + pad, int((b - y0) * scale) + pad),
                     (int((c - x0) * scale) + pad, int((d - y0) * scale) + pad), 0, 4, cv2.LINE_AA)
    cands = [_read(img)]
    # (b) the PDF itself, letters ~32 px tall, thickened by 2 px
    dpi = int(72 * 32 / (H / k))
    clip = fitz.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2) & page.rect
    pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=fitz.csGRAY) if not clip.is_empty else None
    if pix is not None and pix.w > 4 and pix.h > 4:
        im = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
        ink = cv2.dilate((im < 200).astype(np.uint8), np.ones((2, 2), np.uint8))
        im = cv2.copyMakeBorder(255 - ink * 255, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        cands.append(_read(im))
    else:
        cands.append(("", 0.0))
    return {"cands": cands, "text": cands[0][0], "conf": cands[0][1], "members": members,
            "center": (float((x0 + x1) / 2), float((y0 + y1) / 2)),
            "bbox": (float(x0), float(y0), float(x1), float(y1))}


# --------------------------------------------------------------------------- #
# 4. Token parsing
# --------------------------------------------------------------------------- #

def shape_of(t):
    return re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", t))


AREA_RE = re.compile(r"(\d{1,5})\.(\d{2})")
CODE_RE = re.compile(r"\(([0-9OISZBGD]{3}|[WXY]{3})\)?|\(?([WXY]{3})\)?")


def parse_code(t):
    m = CODE_RE.search(t)
    if not m:
        return None, t
    c = m.group(1) or m.group(2)
    if c not in ("WWW", "XXX", "YYY"):
        c = "".join(TO_DIGIT.get(ch, ch) for ch in c)
        if not c.isdigit():
            return None, t
    return c, (t[:m.start()] + t[m.end():])


def _zeros(t):
    """'WO101' -> 'W0101': a letter O next to a digit is almost always a zero."""
    return re.sub(r"O(?=\d)|(?<=\d)O", "0", t)


def classify_tokens(reads):
    """Split reads into room ids, area labels and use codes. The room-id pattern
    (letters, digit count, leading digit) is learned from reads that are already
    clean, then used to pick between the two OCR readings and fix look-alikes."""
    # learn the pattern
    for r in reads:
        r["cands"] = [(_zeros(t.upper()), c) for t, c in r["cands"]]
    shapes, leads = Counter(), Counter()
    for r in reads:
        for t, _ in r["cands"]:
            _, rest = parse_code(t.upper())
            m = re.fullmatch(r"([A-Z]{0,2})(\d{3,6})([A-Z]{0,3})", rest.strip("()."))
            if m:
                shapes[(len(m.group(1)), len(m.group(2)))] += 1
    pattern = None
    if shapes:
        (npre, ndig), _ = shapes.most_common(1)[0]
        for r in reads:
            for t, _ in r["cands"]:
                m = re.fullmatch(r"([A-Z]{%d})(\d{%d})([A-Z]{0,3})" % (npre, ndig), t.upper().strip("()."))
                if m:
                    leads[m.group(1) + m.group(2)[0]] += 1
        lead = leads.most_common(1)[0][0] if leads else ""
        pattern = {"prefix_letters": npre, "digits": ndig, "lead": lead}

    def as_id(t):
        """-> (id, needed_fixing) or None"""
        if pattern is None:
            return None
        npre, ndig = pattern["prefix_letters"], pattern["digits"]
        t = t.strip("().")
        # CAD stroke-font "3" often reads as "35": if there is exactly one digit too
        # many and dropping a 5 after a 3 fits the pattern, drop it
        m35 = re.fullmatch(r"([A-Z]{%d})(\d{%d})([A-Z]{0,3})" % (npre, ndig + 1), t)
        if m35 and "35" in m35.group(2):
            core35 = m35.group(2).replace("35", "3", 1)
            if (m35.group(1) + core35[:1]) == pattern["lead"]:
                return m35.group(1) + core35 + m35.group(3), True
        if len(t) < npre + ndig or len(t) > npre + ndig + 3 or "." in t:
            return None
        pre, core, suf = t[:npre], t[npre:npre + ndig], t[npre + ndig:]
        fixed_core = "".join(TO_DIGIT.get(ch, ch) for ch in core)
        if not fixed_core.isdigit() or (pre and not pre.isalpha()) or (suf and not suf.isalpha()):
            return None
        if sum(ch.isdigit() for ch in core) < max(2, ndig - 1):
            return None
        rid = pre + fixed_core + suf
        return rid, rid != t

    ids, areas, codes = [], [], []
    for r in reads:
        ev = [t.upper() for t, _ in r["cands"] if re.fullmatch(r"E\d{1,2}\.\d", t.upper())]
        if ev:
            r.update(id=ev[0], raw_id=ev[0], corrected=False, agree=len(ev) > 1, pattern_ok=True,
                     elevator=True, text=ev[0])
            ids.append(r)
            continue
        best = None   # (score, kind, value, raw, conf)
        votes = Counter()
        for i, (t, conf) in enumerate(r["cands"]):
            t = t.upper()
            if not t:
                continue
            m = AREA_RE.search(t)
            if m and "(" not in t:
                cand = (3 - i * 0.1, "area", float(f"{m.group(1)}.{m.group(2)}"), t, conf, None)
            else:
                code, rest = parse_code(t)
                got = as_id(rest) if rest.strip("(). ") else None
                if got:
                    rid, fixed = got
                    ok = pattern and (rid[:pattern["prefix_letters"] + 1] == pattern["lead"])
                    score = 2 + (0.5 if not fixed else 0) + (0.4 if ok else 0) - i * 0.1
                    cand = (score, "id", rid, t, conf, code)
                    votes[rid] += 1
                elif code:
                    cand = (1.5 - i * 0.1, "code", code, t, conf, None)
                else:
                    continue
            if best is None or cand[0] > best[0]:
                best = cand
        if best is None:
            continue
        score, kind, val, raw, conf, code = best
        r["text"], r["conf"] = raw, conf
        if kind == "area":
            r["area_sqft"] = val; areas.append(r)
        elif kind == "code":
            r["code"] = val; codes.append(r)
        else:
            r["id"], r["raw_id"] = val, raw
            r["corrected"] = val != raw.strip("().") and not raw.startswith(val)
            r["agree"] = votes[val] >= 2
            r["pattern_ok"] = pattern and val[:pattern["prefix_letters"] + 1] == pattern["lead"]
            ids.append(r)
            if code:   # "1200HL (WWW)" on one line
                codes.append({**r, "code": code})
    return ids, areas, codes, pattern


# --------------------------------------------------------------------------- #
# 5. Main pipeline
# --------------------------------------------------------------------------- #

def run(pdf, page_no, scale_arg, out_dir, name=None, text_height_arg=None):
    if not find_tesseract():
        sys.exit(NO_TESSERACT)
    doc = fitz.open(pdf)
    page = doc[page_no - 1]
    if page.rotation:
        # the sheet is stored sideways with a "rotate when shown" flag; bake the turn in
        # so the line work, the lettering and the pictures all use the upright sheet
        page.remove_rotation()
    name = name or f"{Path(pdf).stem}_p{page_no}"
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print("  ", *a)

    paths = load_paths(page)
    log(f"{len(paths)} vector paths on page {page_no}")
    # title block: everything below the highest long horizontal rule in the lower half
    PW, PH = page.rect.width, page.rect.height
    rules = [s_[1] for p in paths for s_ in p.segs
             if abs(s_[1] - s_[3]) < 0.5 and abs(s_[2] - s_[0]) > 0.5 * PW and s_[1] > 0.5 * PH]
    title_y = min(rules) if rules else PH
    # sheet frame: long lines hugging the page edge
    frame = [0.0, 0.0, PW, title_y]
    for p in paths:
        for (a, b, c, d) in p.segs:
            if abs(b - d) < 0.5 and abs(c - a) > 0.6 * PW and (b < 0.07 * PH or b > 0.93 * PH):
                p.role = "outside"
                frame[1] = max(frame[1], b) if b < 0.5 * PH else frame[1]
            if abs(a - c) < 0.5 and abs(d - b) > 0.6 * PH and (a < 0.07 * PW or a > 0.93 * PW):
                p.role = "outside"
                if a < 0.5 * PW:
                    frame[0] = max(frame[0], a)
                else:
                    frame[2] = min(frame[2], a)
    for p in paths:
        if p.bbox[3] > title_y - 1:
            p.role = "outside"
    if len(paths) < 200:
        sys.exit("This page has almost no vector line work; it is probably a scan. "
                 "Scans need the raster path, which this rough version doesn't have.")

    # ---- scale
    stated_k = parse_scale(scale_arg) if scale_arg else None
    # door radius in pt, to estimate or check the scale: use only quarter arcs that
    # have a straight leaf from the center to one end (that's what makes it a door)
    segs_all = [s_ for p in paths if p.role == "wall" and not p.curved for s_ in p.segs]
    S_ = np.array(segs_all) if segs_all else np.zeros((0, 4))
    radii = []
    for p in paths:
        if len(p.pts) >= 6 and not p.filled and p.role == "wall":
            cx, cy, r, res, sw = fit_circle(p.pts)
            apts = p.pts
            if res >= 0.15 * r and p.cpts is not None and len(p.pts) - len(p.cpts) <= 8:
                cx, cy, r, res, sw = fit_circle(p.cpts)
                apts = p.cpts
            if not (res < 0.15 * r and 70 <= sw <= 110 and r > 1):
                continue
            ang = np.unwrap(np.arctan2(apts[:, 1] - cy, apts[:, 0] - cx))
            ends = [(cx + r * math.cos(ang.min()), cy + r * math.sin(ang.min())),
                    (cx + r * math.cos(ang.max()), cy + r * math.sin(ang.max()))]
            tol = 0.2 * r
            for (ex, ey) in ends:
                d1 = np.hypot(S_[:, 0] - cx, S_[:, 1] - cy) < tol
                d2 = np.hypot(S_[:, 2] - ex, S_[:, 3] - ey) < tol
                d3 = np.hypot(S_[:, 2] - cx, S_[:, 3] - cy) < tol
                d4 = np.hypot(S_[:, 0] - ex, S_[:, 1] - ey) < tol
                if ((d1 & d2) | (d3 & d4)).any():
                    radii.append(r); break
    door_k = None
    if len(radii) >= 3:
        door_k = 2.9 / float(np.median(radii))   # a 3'-0" door draws a ~2'-10" swing
    k = stated_k or door_k
    if k is None:
        sys.exit("No --scale given and no door swings found to estimate one.")
    log(f"scale: {k:.4f} ft/pt (stated {stated_k and round(stated_k, 4)}, from doors {door_k and round(door_k, 4)})")

    # ---- symbols
    doors = find_door_arcs(paths, k)
    if not doors:
        sys.exit("No door swings found at this scale; check --scale.")
    attach_leaves(doors, paths)
    # region of interest: where the doors are, plus a margin
    H = np.array([d.hinge for d in doors])
    # ignore stray arcs far from every other door (logos, north arrows, details)
    if len(H) > 4:
        D2 = np.hypot(H[:, None, 0] - H[None, :, 0], H[:, None, 1] - H[None, :, 1]) * k
        D2.sort(1)
        ok = D2[:, 2] < 80
        doors = [d for d, o in zip(doors, ok) if o]
        H = H[ok]
    m = 25 / k
    roi = [H[:, 0].min() - m, H[:, 1].min() - m, H[:, 0].max() + m, H[:, 1].max() + m]
    # grow it to take in line work that reaches past the doors (a room at the edge of the
    # plan must stay closed), but never past the sheet frame or into the title block
    touches = lambda b: not (b[2] < roi[0] or b[0] > roi[2] or b[3] < roi[1] or b[1] > roi[3])
    for _ in range(4):
        grown = False
        for p in paths:
            if p.role == "outside" or not touches(p.bbox):
                continue
            b = p.bbox
            new = [min(roi[0], b[0] - m / 2), min(roi[1], b[1] - m / 2), max(roi[2], b[2] + m / 2), max(roi[3], b[3] + m / 2)]
            if new != roi:
                roi, grown = new, True
        if not grown:
            break
    roi = (max(roi[0], frame[0] + 2), max(roi[1], frame[1] + 2), min(roi[2], frame[2] - 2), min(roi[3], frame[3] - 2))
    for p in paths:
        if not touches(p.bbox):
            p.role = "outside"
    flights = find_stair_treads(paths, k)
    xsyms = find_x_symbols(paths, k)
    # ---- text
    # Lettering size: try the most common small-stroke heights, read a sample of text
    # lines at each, and keep the size whose sample reads as the most labels.
    if text_height_arg:
        Ht = text_height_arg
        lines = cluster_text(paths, k, Ht, roi)
    else:
        looks_like_label = re.compile(r"\d{3}|\(\w{3}\)|\d\.\d\d")
        cands_h, best = [], None
        for h_ in text_heights(paths, k):
            if all(abs(h_ - c_) > 0.12 * c_ for c_ in cands_h):
                cands_h.append(h_)
        for h_ in cands_h:
            ls = cluster_text(paths, k, h_, roi)
            if not ls:
                continue
            rng = np.random.default_rng(0)
            pick = [ls[i] for i in rng.choice(len(ls), min(36, len(ls)), replace=False)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                rs = list(ex.map(lambda mem: ocr_line(page, paths, mem, k, h_), pick))
            hit_h = [(r["bbox"][3] - r["bbox"][1]) * k for r in rs
                     if any(looks_like_label.search(t) for t, _ in r["cands"])]
            score = len(hit_h) / len(pick) * len(ls)
            if hit_h and (best is None or score > best[0]):
                best = (score, float(np.median(hit_h)))
        if best is None:
            sys.exit("No readable labels found on this page.")
        # the measured height of lines that read as labels is the real lettering size
        Ht = round(best[1], 2)
        lines = cluster_text(paths, k, Ht, roi)
    log(f"{len(doors)} doors, {len(flights)} stair flights, {len(xsyms)} X symbols, lettering {Ht:.2f} ft tall")
    with ThreadPoolExecutor(max_workers=4) as ex:
        reads = list(ex.map(lambda mem: ocr_line(page, paths, mem, k, Ht), lines))
    ids, areas, codes, pattern = classify_tokens(reads)
    DEBUG.update(reads=reads)
    # strokes that read as numbers or codes are ink, not walls, even when they made no sense
    # as a label. Anything else stays as line work: door frames can read as "II" or "H".
    for r in reads:
        texty = any(len(t) >= 4 and (sum(ch.isdigit() for ch in t) >= 3 or "(" in t) for t, _ in r["cands"])
        # the unit after an area ("246 FT2") when it was lettered as a line of its own
        texty = texty or any(t.upper().replace(" ", "").rstrip(".") in ("FT", "FT2", "SF", "SQFT") for t, _ in r["cands"])
        if "id" in r or "area_sqft" in r or "code" in r or texty:
            for i in r["members"]:
                paths[i].role = "text"
    log(f"{len(lines)} text lines read: {len(ids)} room ids, {len(areas)} areas, {len(codes)} use codes; pattern {pattern}")

    # ---- rasterize
    Wc = int((roi[2] - roi[0]) * k / CELL) + 1
    Hc = int((roi[3] - roi[1]) * k / CELL) + 1
    to_c = lambda x, y: (int(round((x - roi[0]) * k / CELL)), int(round((y - roi[1]) * k / CELL)))
    walls = np.zeros((Hc, Wc), np.uint8)
    for p in paths:
        if p.role == "wall":
            if p.filled and len(p.pts) >= 3:
                cv2.fillPoly(walls, [np.array([to_c(x, y) for x, y in p.pts], np.int32)], 1)
            for (a, b, c, d) in p.segs:
                cv2.line(walls, to_c(a, b), to_c(c, d), 1, 1)
    closures = np.zeros_like(walls)
    for d in doors:
        ends = [d.closed_end] if d.closed_end else d.ends
        for e in ends:
            cv2.line(closures, to_c(*d.hinge), to_c(*e), 1, 2)
    barrier = walls | closures
    DEBUG.update(walls=walls, closures=closures, roi=roi, k=k, to_c=to_c)
    disk = lambda r_ft: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r_ft / CELL) + 1,) * 2)

    # outdoors: flood from the edge after sealing gaps up to ~4 ft (open doorways, glass)
    sealed = cv2.dilate(barrier, disk(2.0))
    n, lab = cv2.connectedComponents((1 - sealed).astype(np.uint8), connectivity=4)
    edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    outdoor = np.isin(lab, list(edge)).astype(np.uint8)
    # grow back toward the walls without crossing them (4-connected steps can't slip
    # through a 1-cell diagonal line)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    open_ = (1 - barrier).astype(np.uint8)
    for _ in range(int(2.2 / CELL) + 1):
        outdoor = cv2.dilate(outdoor, cross) & open_

    # spaces: free cells bounded by walls and closed doors
    free = ((1 - barrier) & (1 - outdoor)).astype(np.uint8)
    n, reg = cv2.connectedComponents(free, connectivity=4)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 3) * CELL
    keep = np.zeros(n, bool)
    maxr = np.zeros(n)
    np.maximum.at(maxr, reg.ravel(), dist.ravel())
    area_c = np.bincount(reg.ravel(), minlength=n)
    for i in range(1, n):
        keep[i] = maxr[i] >= 0.7 and area_c[i] * CELL * CELL >= 6   # drop wall cavities, slivers
    reg = np.where(keep[reg], reg, 0)
    DEBUG.update(outdoor=outdoor, reg0=reg.copy())

    # ---- labels -> spaces
    def cell_region(x, y, search_ft=1.5):
        cx, cy = to_c(x, y)
        if 0 <= cy < Hc and 0 <= cx < Wc and reg[cy, cx]:
            return int(reg[cy, cx])
        rr = int(search_ft / CELL)
        y0, y1, x0, x1 = max(0, cy - rr), min(Hc, cy + rr + 1), max(0, cx - rr), min(Wc, cx + rr + 1)
        win = reg[y0:y1, x0:x1]
        ys, xs = np.nonzero(win)
        if not len(ys):
            return 0
        j = np.argmin((ys + y0 - cy) ** 2 + (xs + x0 - cx) ** 2)
        return int(win[ys[j], xs[j]])

    for t in ids + areas + codes:
        t["region"] = cell_region(*t["center"])
    by_region = defaultdict(lambda: {"ids": [], "areas": [], "codes": []})
    for t in ids:
        by_region[t["region"]]["ids"].append(t)
    for t in areas:
        by_region[t["region"]]["areas"].append(t)
    for t in codes:
        by_region[t["region"]]["codes"].append(t)

    issues = []
    SEV = {"separate_section": "high", "unreachable_space": "high", "area_mismatch": "high",
           "duplicate_label": "high", "label_outside_space": "medium", "check_label": "medium",
           "unlabeled_space": "medium", "unlabeled_large_space": "high"}
    def issue(kind, at_pt, msg, **extra):
        extra.setdefault("severity", SEV.get(kind, "medium"))
        issues.append({"kind": kind, "at": to_m(*at_pt), "message": msg, **extra})
    to_m = lambda x, y: [round((x - roi[0]) * k * FT_TO_M, 3), round((y - roi[1]) * k * FT_TO_M, 3)]

    for t in by_region.get(0, {"ids": []})["ids"]:
        issue("label_outside_space", t["center"], f"Room label {t['id']} isn't inside a detected space", room=t["id"])

    # split spaces holding several room ids (open archways, cased openings) by nearest label
    next_id = reg.max() + 1
    space_of_id = {}
    split_note = []
    siblings = []
    for rgn, g in list(by_region.items()):
        uniq = {}
        for t in g["ids"]:
            uniq.setdefault(t["id"], t)
        if rgn == 0 or len(uniq) <= 1:
            continue
        ys, xs = np.nonzero(reg == rgn)
        pts = np.array([to_c(*t["center"]) for t in uniq.values()])
        d2 = (xs[:, None] - pts[None, :, 0]) ** 2 + (ys[:, None] - pts[None, :, 1]) ** 2
        own = d2.argmin(1)
        for j, t in enumerate(uniq.values()):
            sel = own == j
            nid = rgn if j == 0 else next_id
            if j:
                reg[ys[sel], xs[sel]] = nid; next_id += 1
            by_region[nid]  # create
            if j:
                by_region[nid]["ids"] = [t]
        by_region[rgn]["ids"] = [list(uniq.values())[0]]
        # re-home areas and codes to the nearest id
        for kind in ("areas", "codes"):
            moved = by_region[rgn][kind]; by_region[rgn][kind] = []
            for a in moved:
                cx, cy = to_c(*a["center"])
                by_region[int(reg[cy, cx]) if reg[cy, cx] else rgn][kind].append(a)
        split_note.append(sorted(uniq))
        siblings.append([int(x) for x in np.unique(reg[ys, xs])])

    # ---- spaces
    spaces = []
    stair_regions = set()
    for f in flights:
        votes = Counter()
        for (a, b, c, d) in f["segs"]:
            r = cell_region((a + c) / 2, (b + d) / 2, search_ft=1.0)
            if r:
                votes[r] += 1
        if votes:
            r, v = votes.most_common(1)[0]
            if v >= 0.4 * len(f["segs"]) and (reg == r).sum() * CELL * CELL < 500:
                stair_regions.add(r)
    x_regions = {}
    for x in xsyms:
        r = cell_region(*x["center"], search_ft=1)
        if r:
            x_regions[r] = x

    all_regions = [r for r in np.unique(reg) if r]
    for rgn in all_regions:
        mask = (reg == rgn).astype(np.uint8)
        ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) & barrier
        a_sqft = float((mask.sum() + 0.5 * ring.sum()) * CELL * CELL)
        g = by_region.get(rgn, {"ids": [], "areas": [], "codes": []})
        tid = g["ids"][0] if g["ids"] else None
        code = Counter(c["code"] for c in g["codes"]).most_common(1)[0][0] if g["codes"] else None
        area_lbl = None
        if g["areas"] and tid:
            a = min(g["areas"], key=lambda a: math.hypot(a["center"][0] - tid["center"][0], a["center"][1] - tid["center"][1]))
            area_lbl = a["area_sqft"]
            alts = []
            for t_, _ in a["cands"]:
                m_ = AREA_RE.search(t_)
                if m_:
                    alts.append(float(f"{m_.group(1)}.{m_.group(2)}"))
            area_alts = sorted(set(alts))
        else:
            area_alts = []
        if not tid and a_sqft < 25:
            continue                          # closets, chases, fixture pockets
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 0.6, True)[:, 0, :]
        poly = [[round(px * CELL * FT_TO_M, 3), round(py * CELL * FT_TO_M, 3)] for px, py in c]
        ys, xs = np.nonzero(mask)
        # label position if we have one, otherwise the deepest interior point
        if tid:
            anchor = tid["center"]
        else:
            dd = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            j = np.unravel_index(dd.argmax(), dd.shape)
            anchor = (roi[0] + j[1] * CELL / k, roi[1] + j[0] * CELL / k)

        typ, why = classify_space(tid["id"] if tid else None, code, rgn in stair_regions, x_regions.get(rgn), a_sqft)
        sp_extra = {"_tid": tid, "_area_lbl": area_lbl, "_anchor": anchor, "_area_alts": area_alts}
        sp = {"id": tid["id"] if tid else None, "region": int(rgn), "type": typ, "type_reason": why,
              "use_code": code, "use": describe_code(code),
              "area_sqft_label": area_lbl, "area_sqft_measured": round(a_sqft, 1),
              "label_at": to_m(*anchor), "polygon": poly,
              "label_confidence": round(tid["conf"] / 100, 2) if tid else None,
              "label_corrected": bool(tid and tid["corrected"])}
        sp.update(sp_extra)
        spaces.append(sp)

    # duplicate ids
    cnt = Counter(s["id"] for s in spaces if s["id"])
    for rid, c in cnt.items():
        if c > 1:
            s = next(s for s in spaces if s["id"] == rid)
            issue("duplicate_label", (0, 0), f"{rid} appears {c} times", room=rid)

    result_scale_check = [None]

    # ---- doors: which spaces they connect, entrances
    regid_to_space = {s["region"]: s for s in spaces}
    def sides_for(d, b):
        a = d.hinge
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L, dx / L
        sides = []
        for sgn in (1, -1):
            for off in (0.75, 1.25, 1.75, 2.5, 3.5, 4.5):
                px, py = mx + sgn * nx * off / k, my + sgn * ny * off / k
                cx, cy = to_c(px, py)
                if not (0 <= cy < Hc and 0 <= cx < Wc):
                    sides.append("edge"); break
                if outdoor[cy, cx]:
                    sides.append("outdoors"); break
                if reg[cy, cx] in regid_to_space:
                    sides.append(regid_to_space[reg[cy, cx]]["region"]); break
            else:
                sides.append(None)
        return sides

    def good(sd):
        return sd[0] is not None and sd[1] is not None and sd[0] != sd[1]

    for d in doors:
        # try the swing from the leaf first, then the other arc end; keep the
        # orientation whose two sides land in two different places
        order = ([d.closed_end] if d.closed_end else []) + [e for e in d.ends if e != d.closed_end]
        best = None
        for b in order:
            sd = sides_for(d, b)
            if good(sd):
                best = (b, sd); break
            if best is None or sum(x is not None for x in sd) > sum(x is not None for x in best[1]):
                best = (b, sd)
        d.closed_end, d.sides = best
        d.entrance = "outdoors" in d.sides

    # pair double doors: hinges ~2r apart, closed ends meeting
    for i, d in enumerate(doors):
        for j in range(i + 1, len(doors)):
            e = doors[j]
            if d.closed_end and e.closed_end and math.hypot(d.closed_end[0] - e.closed_end[0], d.closed_end[1] - e.closed_end[1]) * k < 0.5:
                d.double_with, e.double_with = j, i

    entrances = sum(d.entrance for d in doors)

    # Elevator doors slide, so no swing is drawn and the closed panels look like wall.
    # Link every elevator car to the nearest hallway or lobby (failing that, any space).
    assumed = []
    carve = np.zeros_like(walls)
    door_regions = {int(x) for d in doors for x in d.sides if isinstance(x, (int, np.integer))}
    circ = [s["region"] for s in spaces if s["type"] in ("corridor", "lobby")]
    other = [s["region"] for s in spaces if s["type"] not in ("elevator", "shaft", "outdoor?")]
    for sp in spaces:
        if sp["type"] != "elevator" or sp["region"] in door_regions:
            continue
        ys, xs = np.nonzero(reg == sp["region"])
        ex, ey = int(xs.mean()), int(ys.mean())
        best = None
        for pool, reach in ((circ, 14.0), (other, 9.0)):
            ty, tx = np.nonzero(np.isin(reg, [r_ for r_ in pool if r_ != sp["region"]]))
            if not len(tx):
                continue
            j = int(np.argmin((tx - ex) ** 2 + (ty - ey) ** 2))
            if math.hypot(tx[j] - ex, ty[j] - ey) * CELL <= reach:
                best = (int(tx[j]), int(ty[j])); break
        if not best:
            continue
        cv2.circle(carve, (ex, ey), int(1.0 / CELL), 1, -1)
        cv2.line(carve, (ex, ey), best, 1, int(1.5 / CELL))
        at = (roi[0] + (ex + best[0]) / 2 * CELL / k, roi[1] + (ey + best[1]) / 2 * CELL / k)
        d = Door(at, 1.75 / k, [at, at])
        d.closed_end, d.sides = at, [sp["region"], int(reg[best[1], best[0]])]
        doors.append(d)
        assumed.append(len(doors) - 1)

    # These plans outline every space, so a hallway and a lobby (or two hallways) are often
    # separated by one drawn line with no wall behind it. Open those boundaries.
    open_pairs = []
    if len(circ) >= 2:
        Lc = np.where(np.isin(reg, circ), reg, 0).astype(np.float32)
        k5 = np.ones((5, 5), np.uint8)
        mx_ = cv2.dilate(Lc, k5)
        mn_ = -cv2.dilate(-np.where(Lc > 0, Lc, 1e9).astype(np.float32), k5)
        Z = ((reg == 0) & (mn_ < 1e8) & (mx_ != mn_)).astype(np.uint8)
        nz, zl, zs, _ = cv2.connectedComponentsWithStats(Z, 8)
        for j in range(1, nz):
            if zs[j, 4] < 8:
                continue
            comp_ = (zl == j).astype(np.uint8)
            grown_ = cv2.dilate(comp_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            carve |= grown_ & ((Lc > 0) | (comp_ > 0)).astype(np.uint8)
            open_pairs.append(sorted({int(v) for v in np.unique(Lc[cv2.dilate(comp_, k5) > 0]) if v}))

    # small unlabeled spaces reached only from labeled rooms are part of those rooms
    # (suite bathrooms, closets); other unlabeled spaces go to review
    nbrs = defaultdict(set)
    for d in doors:
        rs = [int(x) for x in d.sides if isinstance(x, (int, np.integer))]
        for a_ in rs:
            for b_ in rs:
                if a_ != b_ and a_ in regid_to_space and b_ in regid_to_space:
                    nbrs[a_].add(b_)
    for sp in spaces:
        if sp["id"]:
            continue
        labeled = [regid_to_space[n]["id"] for n in nbrs[sp["region"]] if regid_to_space[n]["id"]]
        unl = [n for n in nbrs[sp["region"]] if not regid_to_space[n]["id"]]
        if sp["type"] == "shaft":
            continue
        if sp["area_sqft_measured"] <= 120 and labeled and not unl:
            sp["type"], sp["type_reason"] = "attached", "small unlabeled space opening only into " + ", ".join(sorted(labeled))
            sp["attached_to"] = sorted(labeled)
        elif sp["area_sqft_measured"] > 1500:
            issue("unlabeled_large_space", sp["_anchor"], f"Large unlabeled area ({sp['area_sqft_measured']:.0f} sq ft) with doors. Kept walkable; check whether it is a room, an atrium or a courtyard.", region=sp["region"])
        else:
            issue("unlabeled_space", sp["_anchor"], f"Space of {sp['area_sqft_measured']:.0f} sq ft has no room number", region=sp["region"],
                  severity="low" if sp["area_sqft_measured"] < 40 else "medium")

    # label confidence and area checks (attached spaces count toward their rooms)
    share = defaultdict(float)
    for sp in spaces:
        for rid in sp.get("attached_to", []):
            share[rid] += sp["area_sqft_measured"] / len(sp["attached_to"])
    area_ratio = []
    for sp in spaces:
        tid = sp["_tid"]
        if not tid:
            continue
        if not tid["agree"] and (tid["conf"] < 70 or tid["corrected"] or not tid["pattern_ok"]):
            issue("check_label", tid["center"], f"Read {tid['raw_id']!r} as {tid['id']}; the two OCR passes disagree", room=tid["id"])
        if sp["_area_lbl"]:
            meas = sp["area_sqft_measured"] + share[sp["id"]]
            # when the two OCR passes read the area differently, keep the one that fits
            if len(sp["_area_alts"]) > 1:
                sp["_area_lbl"] = min(sp["_area_alts"], key=lambda v: abs(math.log(meas / v)))
                sp["area_sqft_label"] = sp["_area_lbl"]
            ratio = meas / sp["_area_lbl"]
            area_ratio.append(ratio)
            if not 0.75 <= ratio <= 1.3:
                hint = "two spaces merged (missing wall or door?)" if ratio > 1 else "part of the room cut off (extra wall, or a door not found?)"
                issue("area_mismatch", sp["_anchor"], f"{sp['id']}: label says {sp['_area_lbl']:.0f} sq ft, outline measures {meas:.0f}: {hint}", room=sp["id"])
    if len(area_ratio) >= 5:
        med = float(np.median(area_ratio))
        scale_check = {"median_measured_over_label": round(med, 3),
                       "implied_ft_per_pt": round(k / math.sqrt(med), 5),
                       "rooms_compared": len(area_ratio)}
        log(f"area check: measured/label median {med:.3f} over {len(area_ratio)} rooms")
        result_scale_check[0] = scale_check
    for sp in spaces:
        for key in ("_tid", "_area_lbl", "_anchor", "_area_alts"):
            sp.pop(key, None)


    # ---- walkable grid (doors open), 0.5 ft cells
    clear = cv2.dilate(walls, disk(CLEARANCE))
    usable = np.isin(reg, [s["region"] for s in spaces if s["type"] != "outdoor?"])
    door_cells = np.zeros_like(walls)
    for d in doors:
        b = d.closed_end or d.ends[0]
        cv2.line(door_cells, to_c(*d.hinge), to_c(*b), 1, int(2 * CLEARANCE / CELL) + 3)
    walk = (((usable | (door_cells & (1 - outdoor))) & (1 - clear)) | (door_cells & (1 - walls) & (1 - outdoor))
            | (carve & (1 - outdoor))).astype(np.uint8)
    w2, h2 = int(Wc * CELL / WALK_CELL), int(Hc * CELL / WALK_CELL)
    walk = cv2.resize(walk, (w2, h2), interpolation=cv2.INTER_NEAREST)
    # hallways and lobbies keep no clearance from line work: dashed lines (soffits, door
    # headers) cross them, and routing cost already keeps paths off the walls
    circ_m = np.isin(reg, circ).astype(np.uint8) * 255
    walk |= (cv2.resize(circ_m, (w2, h2), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    nw, wlab, wst, _ = cv2.connectedComponentsWithStats(walk, connectivity=8)
    # sections: spaces linked by doors, or by open archways (spaces split from one region)
    parent = {s["region"]: s["region"] for s in spaces}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a_, b_):
        if a_ in parent and b_ in parent:
            parent[find(a_)] = find(b_)
    for d in doors:
        rs = [int(x) for x in d.sides if isinstance(x, (int, np.integer))]
        for x in rs[1:]:
            union(rs[0], x)
    for sib in siblings + open_pairs:
        for x in sib[1:]:
            union(sib[0], x)
    live = [s for s in spaces if s["type"] not in ("outdoor?", "shaft")]
    comp_of = {s["region"]: find(s["region"]) for s in live}
    # a space with no door at all is its own section
    has_door = set()
    for d in doors:
        for x in d.sides:
            if isinstance(x, (int, np.integer)):
                has_door.add(int(x))
    for sib in siblings + open_pairs:
        has_door.update(sib)
    sizes = Counter(comp_of.values())
    sections = sorted(sizes, key=lambda c: (-sizes[c], c))
    main = sections[0] if sections else None
    for s in spaces:
        c = comp_of.get(s["region"])
        s["section"] = sections.index(c) + 1 if c in sections else None
    at_pt = lambda s: (roi[0] + s["label_at"][0] / FT_TO_M / k, roi[1] + s["label_at"][1] / FT_TO_M / k)
    for c in sections[1:]:
        members = [s for s in live if comp_of[s["region"]] == c]
        named = [s["id"] for s in members if s["id"]]
        if len(members) >= 4:
            issue("separate_section", at_pt(members[0]),
                  f"{len(members)} spaces ({', '.join(named[:6])}{'…' if len(named) > 6 else ''}) don't connect to the main section on this floor. Separate wing, or a missed doorway?",
                  rooms=named, severity="high")
        else:
            for s in members:
                outside_only = any(d.entrance and s["region"] in [x for x in d.sides if isinstance(x, (int, np.integer))] for d in doors)
                if outside_only:
                    issue("exterior_only", at_pt(s), f"{s['id'] or 'Unlabeled space'} only opens to the outside on this floor (exit stair or service room?)",
                          room=s["id"], severity="medium")
                    continue
                if not s["id"] and s["region"] not in has_door and s["area_sqft_measured"] > 300:
                    s["type"] = "outdoor?"
                    issue("unlabeled_large_space", at_pt(s), f"Doorless unlabeled area ({s['area_sqft_measured']:.0f} sq ft): probably outside the building", severity="medium")
                    continue
                small = not s["id"] and s["area_sqft_measured"] < 40
                issue("unreachable_space", at_pt(s),
                      f"{s['id'] or 'Unlabeled space'} ({s['area_sqft_measured']:.0f} sq ft) has no door into the rest of the floor"
                      + (" (probably a closet or chase)" if small else ". Missing door?"),
                      room=s["id"], severity="low" if small else "high")

    # ---- graph: spaces <-> doors
    nodes, edges = [], []
    for s in spaces:
        nodes.append({"id": f"S{s['region']}", "kind": "space", "space": s["id"], "type": s["type"], "at": s["label_at"]})
    door_out = []
    for i, d in enumerate(doors):
        b = d.closed_end or d.ends[0]
        mid = ((d.hinge[0] + b[0]) / 2, (d.hinge[1] + b[1]) / 2)
        did = f"D{i}"
        conn = []
        for sd in d.sides:
            if isinstance(sd, (int, np.integer)):
                conn.append(regid_to_space[int(sd)]["id"] or f"S{int(sd)}")
            elif sd == "outdoors":
                conn.append("outdoors")
        door_out.append({"id": did, "at": to_m(*mid), "hinge": to_m(*d.hinge),
                         "width_m": round(d.r * k * FT_TO_M, 2), "connects": conn,
                         "entrance": d.entrance, "double": d.double_with is not None,
                         "swing_known": d.closed_end is not None and i not in assumed,
                         "assumed": i in assumed})
        nodes.append({"id": did, "kind": "door", "at": to_m(*mid), "entrance": d.entrance})
        for sd in d.sides:
            if isinstance(sd, (int, np.integer)):
                sp = regid_to_space[int(sd)]
                ax, ay = sp["label_at"]; bx, by = to_m(*mid)
                edges.append({"a": did, "b": f"S{int(sd)}", "length_m": round(math.hypot(ax - bx, ay - by), 2)})
    # vertical circulation
    vertical = []
    for s in spaces:
        if s["type"] in ("stairs", "elevator"):
            vertical.append({"space": s["id"], "type": s["type"], "at": s["label_at"]})

    wall_segs = []
    for p in paths:
        if p.role == "wall":
            for (a, b, c, d) in p.segs:
                if math.hypot(c - a, d - b) * k >= 0.3:
                    wall_segs.append(to_m(a, b) + to_m(c, d))

    result = {
        "source": {"file": Path(pdf).name, "page": page_no},
        "units": "meters; x right, y down; plan north is up",
        "origin_pt": [round(float(roi[0]), 3), round(float(roi[1]), 3)],
        "scale": {"ft_per_pt": round(k, 5), "stated": scale_arg, "from_doors_ft_per_pt": door_k and round(door_k, 5),
                  "area_check": result_scale_check[0]},
        "size_m": [round((roi[2] - roi[0]) * k * FT_TO_M, 2), round((roi[3] - roi[1]) * k * FT_TO_M, 2)],
        "room_id_pattern": pattern,
        "walkable_grid": {"file": f"{name}_walkable.png", "cell_m": round(WALK_CELL * FT_TO_M, 4)},
        "summary": {"spaces": len(spaces), "labeled": sum(1 for s in spaces if s["id"]), "doors": len(doors),
                    "entrances": entrances, "stair_flights": len(flights), "issues": len(issues),
                    "sections": len(sections),
                    # how many numbered spaces are joined to the largest group by detected doors
                    "labeled_connected": sum(1 for s in live if s["id"] and comp_of[s["region"]] == main),
                    "sections_with_rooms": len({comp_of[s["region"]] for s in live if s["id"]})},
        "spaces": spaces, "doors": door_out, "vertical": vertical,
        "walls": wall_segs,
        "graph": {"nodes": nodes, "edges": edges},
        "issues": issues,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    cv2.imwrite(str(out_dir / f"{name}_walkable.png"), walk * 255)
    # internals for multi-floor assembly (build_building.py)
    line_roles = ("wall", "door", "leaf", "tread", "xsym")
    DEBUG.update(reg=reg, walk=walk, k=k, roi=roi,
                 linework=[s_ for p in paths if p.role in line_roles for s_ in p.segs],
                 assumed=[d.hinge for i, d in enumerate(doors) if i in assumed])
    draw_overlay(out_dir / f"{name}_overlay.png", walls, reg, spaces, doors, issues, flights, to_c, k, roi, walk, wlab, main)
    log(f"spaces {len(spaces)} ({result['summary']['labeled']} labeled), entrances {entrances}, "
        f"sections {len(sections)}, issues {len(issues)}")
    return result


def describe_code(code):
    if not code:
        return None
    if code in FICM_DETAIL:
        return FICM_DETAIL[code]
    return FICM_CODES.get(code) or FICM_CODES.get(code[:1])


def classify_space(rid, code, has_treads, xsym, area):
    if rid and re.fullmatch(r"E\d{1,2}\.\d", rid):
        return "elevator", "elevator car label (E#.#)"
    suf = re.sub(r"^[A-Z]*\d+", "", rid or "")
    if has_treads:
        return "stairs", "stair treads drawn"
    if xsym is not None and area <= 1.6 * xsym["w_ft"] * xsym["h_ft"]:
        if 4.5 <= xsym["w_ft"] <= 10 and 4.5 <= xsym["h_ft"] <= 10:
            return "elevator", "X symbol filling an elevator-sized space"
        if not rid:
            return "shaft", "X symbol filling the space (shaft, chase or open to below)"
    if code == "WWW":
        if suf == "E":
            return "elevator", "circulation code + E suffix"
        if suf == "EL":
            return "lobby", "circulation code + EL (elevator lobby) suffix"
        if suf in ("S", "SW", "ST"):
            return "stairs", "circulation code + stair suffix"
        if suf in ("L", "EL") or area > 600:
            return "lobby", "circulation code, large or L suffix"
        return "corridor", "circulation code (WWW)"
    if code == "XXX":
        if suf in ("B", "T", "R"):
            return "restroom", "service code + restroom suffix"
        if suf == "J":
            return "janitor", "service code + J suffix"
        return "service", "building service code (XXX)"
    if code == "YYY":
        return "mechanical", "mechanical code (YYY)"
    if code in ("919",):
        return "restroom", "use code 919"
    if code and code[0].isdigit():
        return "room", f"use code {code}"
    if suf in ("HL", "C", "CR"):
        return "corridor", "hall suffix"
    if suf in ("SW", "S"):
        return "stairs", "stair suffix"
    if suf == "E" and area <= 100:
        return "elevator", "elevator suffix on a car-sized space"
    if suf in ("EL", "L", "LS", "LB"):
        return "lobby", "lobby or lounge suffix"
    return ("room", "default") if rid else ("unknown", "no label")


# --------------------------------------------------------------------------- #
# 6. Debug overlay
# --------------------------------------------------------------------------- #

TYPE_COLORS = {  # BGR
    "room": (222, 214, 200), "corridor": (170, 225, 190), "lobby": (150, 215, 170),
    "stairs": (120, 180, 245), "elevator": (230, 170, 120), "restroom": (235, 205, 160),
    "service": (205, 205, 205), "janitor": (205, 205, 205), "mechanical": (185, 185, 185),
    "unknown": (215, 215, 250), "outdoor?": (225, 225, 225), "shaft": (200, 200, 200),
    "attached": (225, 205, 235),
}


def draw_overlay(path, walls, reg, spaces, doors, issues, flights, to_c, k, roi, walk, wlab, main):
    S = 3  # px per cell (cell = 0.25 ft -> 12 px/ft)
    Hc, Wc = walls.shape
    img = np.full((Hc, Wc, 3), 250, np.uint8)
    for s in spaces:
        col = TYPE_COLORS.get(s["type"], (215, 215, 250))
        if s.get("section") and s["section"] > 1:
            col = tuple(int(c * 0.85) for c in col)
        img[reg == s["region"]] = col
    img[walls > 0] = (30, 30, 30)
    img = cv2.resize(img, (Wc * S, Hc * S), interpolation=cv2.INTER_NEAREST)
    P = lambda x, y: tuple(int(v * S) for v in to_c(x, y))
    for d in doors:
        col = (0, 120, 255) if not d.entrance else (0, 0, 220)
        b = d.closed_end or d.ends[0]
        cv2.line(img, P(*d.hinge), P(*b), col, 3)
        cv2.circle(img, P(*d.hinge), 4, col, -1)
    m2px = lambda xy: (int(xy[0] / FT_TO_M / CELL * S), int(xy[1] / FT_TO_M / CELL * S))
    for s in spaces:
        if s["id"]:
            x, y = m2px(s["label_at"])
            t = s["id"]
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x - tw // 2 - 2, y - th - 3), (x + tw // 2 + 2, y + 3), (255, 255, 255), -1)
            cv2.putText(img, t, (x - tw // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (20, 20, 20) if not s["label_corrected"] else (0, 90, 200), 1, cv2.LINE_AA)
    for i, it in enumerate(issues):
        if it["at"] == [0, 0] or it["at"][0] < 0 or it.get("severity") == "low":
            continue
        x, y = m2px(it["at"])
        cv2.circle(img, (x, y), 16, (0, 0, 230), 2)
        cv2.putText(img, str(i + 1), (x + 14, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 230), 2, cv2.LINE_AA)
    # legend
    items = [(t, c) for t, c in TYPE_COLORS.items() if any(s["type"] == t for s in spaces)]
    items += [("door", (0, 120, 255)), ("entrance", (0, 0, 220)), ("issue # (see JSON)", None)]
    x0, y0 = 20, 20
    cv2.rectangle(img, (x0 - 10, y0 - 10), (x0 + 250, y0 + 28 * len(items) + 4), (255, 255, 255), -1)
    cv2.rectangle(img, (x0 - 10, y0 - 10), (x0 + 250, y0 + 28 * len(items) + 4), (120, 120, 120), 1)
    for j, (t, c) in enumerate(items):
        yy = y0 + 28 * j
        if c is None:
            cv2.circle(img, (x0 + 10, yy + 10), 9, (0, 0, 230), 2)
        elif t in ("door", "entrance"):
            cv2.line(img, (x0, yy + 10), (x0 + 22, yy + 10), c, 4)
        else:
            cv2.rectangle(img, (x0, yy), (x0 + 22, yy + 20), c, -1)
            cv2.rectangle(img, (x0, yy), (x0 + 22, yy + 20), (80, 80, 80), 1)
        cv2.putText(img, t, (x0 + 34, yy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, default=1, help="1-based page number")
    ap.add_argument("--scale", help='drawing scale, e.g. "1/32in=1ft" or "1in=50ft"')
    ap.add_argument("--out", default="out")
    ap.add_argument("--name", help="output file prefix")
    ap.add_argument("--text-height", type=float, help="height of room-number lettering in feet, if auto-detection picks the wrong font")
    a = ap.parse_args()
    print(f"Parsing {a.pdf} page {a.page}")
    run(a.pdf, a.page, a.scale, a.out, a.name, a.text_height)
