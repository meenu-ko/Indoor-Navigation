"""Wayfinder service: upload a floorplan PDF, parse it in the background, review and
correct the result, publish it, and serve the published maps to the navigation page.

    pip install fastapi uvicorn python-multipart sqlalchemy pymupdf opencv-python numpy pytesseract
    python server.py              then open http://localhost:8000

Everything lives under data/:  wayfinder.db (the database) and buildings/<id>/ (the PDF,
the parser's per-page output in floors/, the draft in out/, published versions in published/).
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import pymupdf
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from sqlalchemy import delete, select

import parse_floorplan
from db import DATA, Building, Door, Edit, Floor, Job, Session, Shaft, Space, Version, now

HERE = Path(__file__).parent.resolve()
WEB = HERE / "web"
BUILDINGS = DATA / "buildings"
BUILDINGS.mkdir(parents=True, exist_ok=True)
WORKERS = max(1, min(os.cpu_count() or 2, 4))       # pages parsed at the same time
PAGE_TIMEOUT = 20 * 60                              # seconds before a page is given up on
MAX_PDF = 150 * 1024 * 1024
SCALES = ["auto", "1/32in=1ft", "3/64in=1ft", "1/16in=1ft", "3/32in=1ft", "1/8in=1ft",
          "1in=10ft", "1in=20ft", "1in=30ft", "1in=40ft", "1in=50ft", "1in=60ft"]
BUILD_OPS = {"label", "door", "wall", "link"}       # corrections the build step applies
TYPES = ["room", "corridor", "lobby", "stairs", "elevator", "restroom", "service", "mechanical", "janitor", "shaft", "unknown"]


def bdir(bid):
    return BUILDINGS / bid


# --------------------------------------------------------------------------- #
# Background worker: one thread takes jobs from the jobs table, oldest first.
# Parsing runs the same scripts you can run by hand, as separate processes.
# --------------------------------------------------------------------------- #
PROCS = set()               # parser processes running right now, so they can be stopped with the service
STOPPING = threading.Event()


def run_script(args, cwd, log_path, timeout):
    env = dict(os.environ, OMP_THREAD_LIMIT="1", PYTHONIOENCODING="utf-8")
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-W", "ignore", *args], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        PROCS.add(p)
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            log.write(f"\nStopped after {timeout // 60} minutes.\n")
            code = -1
        finally:
            PROCS.discard(p)
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    return code, text


def last_lines(text, n=3):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return " ".join(lines[-n:])[-500:]


def parse_page(bid, page, scale):
    """Parse one page; returns the scale it ended up at (feet per PDF point) or None."""
    with Session() as s:
        fl = s.scalar(select(Floor).where(Floor.building_id == bid, Floor.page == page))
        fl.status, fl.message = "parsing", ""
        s.commit()
    d = bdir(bid)
    (d / "logs").mkdir(exist_ok=True)
    code, text = run_script([str(HERE / "run_floor.py"), "source.pdf", str(page), scale, f"{bid}_p{page}"],
                            d, d / "logs" / f"page{page}.log", PAGE_TIMEOUT)
    jp = d / "floors" / f"{bid}_p{page}.json"
    with Session() as s:
        fl = s.scalar(select(Floor).where(Floor.building_id == bid, Floor.page == page))
        if code != 0 or not jp.exists():
            fl.status, fl.message = "failed", last_lines(text) or "The parser stopped without a result."
            s.commit()
            return None
        J = json.loads(jp.read_text())
        ac = J["scale"].get("area_check") or {}
        fl.status = "parsed"
        fl.ft_per_pt = J["scale"]["ft_per_pt"]
        fl.stats = {"spaces": J["summary"]["spaces"], "labeled": J["summary"]["labeled"], "doors": J["summary"]["doors"],
                    "issues": J["summary"]["issues"], "scale_stated": J["scale"].get("stated"),
                    "area_ratio": ac.get("median_measured_over_label"), "area_rooms": ac.get("rooms_compared", 0)}
        notes = [l.strip() for l in text.splitlines() if "Parsing again" in l or "Keeping it" in l]
        fl.message = notes[-1] if notes else ""
        s.commit()
        return J["scale"].get("stated") or f"{J['scale']['ft_per_pt']:.5f}ft/pt"


def do_parse(job):
    bid, pages = job.building_id, list(job.pages or [])
    with Session() as s:
        b = s.get(Building, bid)
        b.status, b.message = "parsing", ""
        base = b.scale_used or b.scale
        own = {f.page: f.scale for f in s.scalars(select(Floor).where(Floor.building_id == bid)) if f.scale}
        todo = s.scalars(select(Floor).where(Floor.building_id == bid, Floor.page.in_(pages))).all()
        if job.message == "resumed":
            # the service was stopped partway: pages that had finished stay as they are
            pages = [f.page for f in todo if f.status != "parsed"]
        for f in todo:
            if f.page in pages:
                f.status = "queued"
        s.commit()
    if base == "auto":
        # work the scale out on one typical page, then use it for the rest
        free = [p for p in pages if p not in own] or pages
        probe = free[len(free) // 2]
        found = parse_page(bid, probe, own.get(probe, "auto"))
        pages = [p for p in pages if p != probe]
        if found:
            base = found
            with Session() as s:
                s.get(Building, bid).scale_used = found
                s.commit()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda p: None if STOPPING.is_set() else parse_page(bid, p, own.get(p, base)), pages))
    if STOPPING.is_set():
        return None
    return do_build(job)


def do_build(job):
    bid = job.building_id
    d = bdir(bid)
    with Session() as s:
        b = s.get(Building, bid)
        b.status = "building"
        name, ground = b.name, b.ground
        edits = [dict(e.data, op=e.op, n=e.id, **({"page": e.page} if e.page is not None else {}))
                 for e in s.scalars(select(Edit).where(Edit.building_id == bid).order_by(Edit.id)) if e.op in BUILD_OPS]
        parsed = s.scalars(select(Floor).where(Floor.building_id == bid, Floor.status == "parsed")).all()
        s.commit()
    if not parsed:
        with Session() as s:
            first = s.scalar(select(Floor).where(Floor.building_id == bid, Floor.status == "failed").order_by(Floor.page))
        why = f" Page {first.page}: {first.message}" if first and first.message else ""
        return fail(bid, "No page could be parsed." + why)
    (d / "edits.json").write_text(json.dumps(edits))
    (d / "logs").mkdir(exist_ok=True)
    args = [str(HERE / "build_building.py"), bid, name, "--out", "out", "--edits", "edits.json"]
    if ground:
        args += ["--ground", ground]
    code, text = run_script(args, d, d / "logs" / "build.log", 30 * 60)
    out = d / "out" / f"{bid}.json"
    if code != 0 or not out.exists():
        return fail(bid, last_lines(text) or "Joining the floors failed.")
    B = json.loads(out.read_text())
    with Session() as s:
        b = s.get(Building, bid)
        b.status, b.message, b.built_at, b.undone = "review", "", now(), 0
        floors = {f.page: f for f in s.scalars(select(Floor).where(Floor.building_id == bid))}
        for L in B["levels"]:
            f = floors.get(L["page"])
            if f:
                f.key, f.name = L["key"], L["name"]
                f.stats = dict(f.stats or {}, rooms=L["stats"]["rooms"], reachable=L["stats"]["reachable"],
                               filled=L["stats"]["filled"], align=L["stats"]["align"])
        report = {r["n"]: r for r in B.get("edits", [])}
        for e in s.scalars(select(Edit).where(Edit.building_id == bid)):
            if e.id in report:
                e.applied, e.note = report[e.id]["ok"], report[e.id]["note"]
        s.commit()
    return True


def fail(bid, msg):
    with Session() as s:
        b = s.get(Building, bid)
        b.status, b.message = "failed", msg
        s.commit()
    return False


def worker():
    with Session() as s:                    # pick up where a stopped server left off
        for j in s.scalars(select(Job).where(Job.status == "running")):
            j.status, j.message = "queued", "resumed"
        s.commit()
    while not STOPPING.is_set():
        with Session() as s:
            job = s.scalar(select(Job).where(Job.status == "queued").order_by(Job.id))
            if job:
                job.status, job.started_at = "running", now()
                s.commit()
        if not job:
            time.sleep(1)
            continue
        try:
            ok = do_parse(job) if job.kind == "parse" else do_build(job)
            msg = ""
        except Exception as ex:             # keep the worker alive whatever one job does
            ok, msg = False, f"{type(ex).__name__}: {ex}"
            try:
                fail(job.building_id, msg)
            except Exception:
                pass
        if STOPPING.is_set():
            return                          # leave the job "running": the next start picks it up again
        with Session() as s:
            j = s.get(Job, job.id)
            if j:
                j.status, j.message, j.finished_at = ("done" if ok else "failed"), msg, now()
                s.commit()


def enqueue(s, bid, kind, pages=None):
    """Add a job unless the same work is already waiting."""
    waiting = s.scalars(select(Job).where(Job.building_id == bid, Job.status == "queued")).all()
    for j in waiting:
        if j.kind == "parse" and kind == "parse":
            j.pages = sorted(set(j.pages or []) | set(pages or []))
            return j
        if j.kind == kind == "build" or (j.kind == "parse" and kind == "build"):
            return j                        # a waiting parse ends with a build anyway
    j = Job(building_id=bid, kind=kind, pages=pages)
    s.add(j)
    return j


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=worker, daemon=True).start()
    yield
    STOPPING.set()                          # stopping the service stops the parser processes it started
    for p in list(PROCS):
        p.kill()


app = FastAPI(title="Wayfinder", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page(name):
    return FileResponse(WEB / name, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/")
def home():
    return page("home.html")


@app.get("/edit/{bid}")
def editor(bid: str):
    return page("editor.html")


@app.get("/view")
def view_redirect():
    return RedirectResponse("/view/")


@app.get("/view/")
def view():
    return page("viewer.html")


@app.get("/view/buildings.json")
def view_list():
    with Session() as s:
        out = []
        for b in s.scalars(select(Building).where(Building.published_version.is_not(None)).order_by(Building.name)):
            v = s.scalar(select(Version).where(Version.building_id == b.id, Version.number == b.published_version))
            out.append({"id": b.id, "name": b.name, "floors": (v.stats or {}).get("floors", 0), "rooms": (v.stats or {}).get("routable", 0)})
        return out


@app.get("/view/{bid}.json")
def view_building(bid: str):
    with Session() as s:
        b = s.get(Building, bid)
        v = b and s.scalar(select(Version).where(Version.building_id == bid, Version.number == b.published_version))
        if not v:
            raise HTTPException(404, "That building is not published.")
        return FileResponse(DATA / v.path, media_type="application/json", headers={"Cache-Control": "no-cache"})


@app.get("/preview/{bid}")
def preview_redirect(bid: str):
    return RedirectResponse(f"/preview/{bid}/")


@app.get("/preview/{bid}/")
def preview(bid: str):
    return page("viewer.html")


@app.get("/preview/{bid}/buildings.json")
def preview_list(bid: str):
    with Session() as s:
        b = get_building(s, bid)
        return [{"id": b.id, "name": b.name + " (draft)", "floors": b.pages, "rooms": 0}]


@app.get("/preview/{bid}/{name}.json")
def preview_building(bid: str, name: str):
    return draft(bid)


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def get_building(s, bid):
    b = s.get(Building, bid) if re.fullmatch(r"[a-z0-9]{1,40}", bid) else None
    if not b:
        raise HTTPException(404, "No building with that id.")
    return b


def building_json(s, b, detail=False):
    floors = s.scalars(select(Floor).where(Floor.building_id == b.id).order_by(Floor.page)).all()
    job = s.scalar(select(Job).where(Job.building_id == b.id, Job.status.in_(["queued", "running"])).order_by(Job.id))
    edits = s.scalars(select(Edit).where(Edit.building_id == b.id).order_by(Edit.id)).all()
    built = b.built_at
    out = {"id": b.id, "name": b.name, "status": b.status, "message": b.message, "scale": b.scale, "scale_used": b.scale_used,
           "ground": b.ground, "pages": b.pages, "published_version": b.published_version,
           "busy": bool(job), "job": job and {"kind": job.kind, "status": job.status, "pages": job.pages},
           "created_at": b.created_at.isoformat(), "built_at": built and built.isoformat(),
           "floors": [{"page": f.page, "key": f.key, "name": f.name, "status": f.status, "message": f.message,
                       "scale": f.scale, "ft_per_pt": f.ft_per_pt, "stats": f.stats} for f in floors],
           "rooms": sum((f.stats or {}).get("rooms", 0) for f in floors),
           "routable": sum((f.stats or {}).get("reachable", 0) for f in floors),
           "pending_edits": sum(1 for e in edits if e.op in BUILD_OPS and e.applied is None) + (b.undone or 0)}
    if detail:
        out["edits"] = [{"id": e.id, "op": e.op, "page": e.page, "data": e.data, "applied": e.applied, "note": e.note} for e in edits]
    return out


@app.get("/api/meta")
def meta():
    # checked on every load of the home page, so a missing Tesseract shows up before an upload
    return {"scales": SCALES, "types": TYPES, "tesseract": bool(parse_floorplan.find_tesseract()),
            "tesseract_help": parse_floorplan.NO_TESSERACT}


@app.get("/api/buildings")
def list_buildings():
    with Session() as s:
        return [building_json(s, b) for b in s.scalars(select(Building).order_by(Building.created_at.desc()))]


@app.post("/api/buildings")
async def create_building(file: UploadFile = File(...), name: str = Form(...), scale: str = Form("auto")):
    name = name.strip()[:200]
    if not name:
        raise HTTPException(400, "Give the building a name.")
    if scale not in SCALES and not re.fullmatch(r"\d*\.?\d+ft/pt", scale):
        raise HTTPException(400, "That scale isn't one of the choices.")
    data = await file.read(MAX_PDF + 1)
    if len(data) > MAX_PDF:
        raise HTTPException(400, "That file is larger than 150 MB.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
        n = doc.page_count
        lines = len(doc[0].get_drawings()) if n else 0
    except Exception:
        raise HTTPException(400, "That file isn't a PDF this can read.")
    if n == 0:
        raise HTTPException(400, "That PDF has no pages.")
    if lines < 200:
        raise HTTPException(400, "The first page has almost no line work. The parser needs a vector PDF (exported from CAD), not a scan or photo.")
    base = re.sub(r"[^a-z0-9]", "", name.lower())[:24] or "building"
    with Session() as s:
        bid, k = base, 1
        while s.get(Building, bid):
            k += 1
            bid = f"{base}{k}"
        d = bdir(bid)
        d.mkdir(parents=True)
        (d / "source.pdf").write_bytes(data)
        s.add(Building(id=bid, name=name, scale=scale, pages=n))
        for p in range(1, n + 1):
            s.add(Floor(building_id=bid, page=p))
        enqueue(s, bid, "parse", list(range(1, n + 1)))
        s.commit()
        return building_json(s, s.get(Building, bid))


@app.get("/api/buildings/{bid}")
def get_one(bid: str):
    with Session() as s:
        return building_json(s, get_building(s, bid), detail=True)


@app.delete("/api/buildings/{bid}")
def delete_building(bid: str):
    with Session() as s:
        b = get_building(s, bid)
        if s.scalar(select(Job).where(Job.building_id == bid, Job.status == "running")):
            raise HTTPException(409, "This building is being parsed right now. Try again when it finishes.")
        for T in (Floor, Edit, Job, Version, Space, Door, Shaft):
            s.execute(delete(T).where(T.building_id == bid))
        s.delete(b)
        s.commit()
    shutil.rmtree(bdir(bid), ignore_errors=True)
    return {"ok": True}


@app.get("/api/buildings/{bid}/draft.json")
def draft(bid: str):
    with Session() as s:
        get_building(s, bid)
    p = bdir(bid) / "out" / f"{bid}.json"
    if not p.exists():
        raise HTTPException(404, "There is no draft yet.")
    return FileResponse(p, media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/buildings/{bid}/log")
def build_log(bid: str, page: int | None = None):
    """What the build step printed, or with ?page=N what the parser printed for that page."""
    with Session() as s:
        get_building(s, bid)
    p = bdir(bid) / "logs" / ("build.log" if page is None else f"page{int(page)}.log")
    return PlainTextResponse(p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")


def pt(v):
    if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)):
        raise HTTPException(400, "A point must be two numbers.")
    return [round(float(v[0]), 2), round(float(v[1]), 2)]


@app.post("/api/buildings/{bid}/edits")
def add_edit(bid: str, body: dict = Body(...)):
    op = body.get("op")
    with Session() as s:
        get_building(s, bid)
        if op == "label":
            typ = body.get("type")
            if typ not in TYPES:
                raise HTTPException(400, "Unknown kind of space.")
            data = {"at": pt(body.get("at")), "id": str(body.get("id") or "").strip()[:40], "type": typ}
            page_no = int(body["page"])
        elif op in ("door", "wall"):
            data = {"a": pt(body.get("a")), "b": pt(body.get("b"))}
            page_no = int(body["page"])
        elif op == "link":
            if body.get("kind") not in ("stairs", "elevator"):
                raise HTTPException(400, "A link is either stairs or an elevator.")
            a, b_ = body.get("a") or {}, body.get("b") or {}
            data = {"kind": body["kind"], "a": {"page": int(a["page"]), "at": pt(a.get("at"))},
                    "b": {"page": int(b_["page"]), "at": pt(b_.get("at"))}}
            page_no = None
        elif op == "dismiss":
            data = {"at": pt(body.get("at")), "kind": str(body.get("kind") or "")[:40]}
            page_no = int(body["page"])
        else:
            raise HTTPException(400, "Unknown kind of correction.")
        e = Edit(building_id=bid, op=op, page=page_no, data=data, applied=True if op == "dismiss" else None)
        s.add(e)
        s.commit()
        return {"id": e.id}


@app.delete("/api/buildings/{bid}/edits/{eid}")
def remove_edit(bid: str, eid: int):
    with Session() as s:
        e = s.get(Edit, eid)
        if not e or e.building_id != bid:
            raise HTTPException(404, "No such correction.")
        needs_build = e.op in BUILD_OPS and e.applied is not None
        if needs_build:
            b = s.get(Building, bid)
            b.undone = (b.undone or 0) + 1
        s.delete(e)
        s.commit()
        return {"ok": True, "needs_build": needs_build}


@app.post("/api/buildings/{bid}/rebuild")
def rebuild(bid: str):
    with Session() as s:
        get_building(s, bid)
        enqueue(s, bid, "build")
        s.commit()
        return {"ok": True}


@app.post("/api/buildings/{bid}/reparse")
def reparse(bid: str, body: dict = Body(default={})):
    """Parse pages again (all of them unless `pages` is given). Corrections are kept."""
    with Session() as s:
        b = get_building(s, bid)
        pages = [int(p) for p in body.get("pages") or range(1, b.pages + 1) if 1 <= int(p) <= b.pages]
        enqueue(s, bid, "parse", pages)
        s.commit()
        return {"ok": True, "pages": pages}


@app.post("/api/buildings/{bid}/floors/{page_no}/scale")
def set_scale(bid: str, page_no: int, body: dict = Body(...)):
    """Set one page's scale from two points a known distance apart (or clear it), then parse it again."""
    with Session() as s:
        get_building(s, bid)
        fl = s.scalar(select(Floor).where(Floor.building_id == bid, Floor.page == page_no))
        if not fl:
            raise HTTPException(404, "No such page.")
        if body.get("clear"):
            fl.scale = None
        else:
            a, b_ = pt(body.get("a")), pt(body.get("b"))
            feet = float(body.get("feet") or 0)
            dist = math.hypot(a[0] - b_[0], a[1] - b_[1])
            if not (0.5 <= feet <= 5000) or dist < 5:
                raise HTTPException(400, "Pick two points well apart and give the distance between them in feet.")
            fl.scale = f"{feet / dist:.5f}ft/pt"
        enqueue(s, bid, "parse", [page_no])
        s.commit()
        return {"ok": True, "scale": fl.scale}


@app.post("/api/buildings/{bid}/settings")
def settings(bid: str, body: dict = Body(...)):
    with Session() as s:
        b = get_building(s, bid)
        if "name" in body and str(body["name"]).strip():
            b.name = str(body["name"]).strip()[:200]
        if "ground" in body:
            keys = {f.key for f in s.scalars(select(Floor).where(Floor.building_id == bid))}
            g = body["ground"] or None
            if g and g not in keys:
                raise HTTPException(400, "That isn't one of this building's floors.")
            b.ground = g
        enqueue(s, bid, "build")
        s.commit()
        return {"ok": True}


@app.post("/api/buildings/{bid}/publish")
def publish(bid: str):
    """Copy the current draft to a new published version and refresh the search tables."""
    with Session() as s:
        b = get_building(s, bid)
        src = bdir(bid) / "out" / f"{bid}.json"
        if b.status != "review" or not src.exists():
            raise HTTPException(409, "There is no finished draft to publish yet.")
        if s.scalar(select(Job).where(Job.building_id == bid, Job.status.in_(["queued", "running"]))):
            raise HTTPException(409, "A rebuild is still running. Publish when it finishes.")
        B = json.loads(src.read_text())
        number = (b.published_version or 0) + 1
        dest = bdir(bid) / "published" / f"v{number}.json"
        dest.parent.mkdir(exist_ok=True)
        slim = dict(B)                      # the page doesn't need what only the editor uses
        slim["levels"] = [{k: v for k, v in L.items() if k not in ("extra", "issues", "doors", "tf")} for L in B["levels"]]
        slim.pop("edits", None)
        dest.write_text(json.dumps(slim, separators=(",", ":")))
        cell = B["cell_ft"]
        for T in (Space, Door, Shaft):
            s.execute(delete(T).where(T.building_id == bid))
        rooms = routable = 0
        for L in B["levels"]:
            for sp in L["spaces"]:
                if sp["id"]:
                    rooms += 1
                    routable += bool(sp["ok"])
                s.add(Space(building_id=bid, floor_key=L["key"], floor_name=L["name"], room_id=sp["id"], type=sp["t"],
                            use=sp["u"], sqft=sp["sq"], reachable=bool(sp["ok"]), x_ft=sp["l"][0] * cell, y_ft=sp["l"][1] * cell))
            d = L.get("doors", [])
            for i in range(0, len(d) - 1, 2):
                s.add(Door(building_id=bid, floor_key=L["key"], x_ft=d[i] * cell, y_ft=d[i + 1] * cell))
        for sh in B["shafts"]:
            s.add(Shaft(building_id=bid, kind=sh["kind"], name=sh["name"],
                        floors=",".join(B["levels"][st[0]]["key"] for st in sh["stops"])))
        s.add(Version(building_id=bid, number=number, path=str(dest.relative_to(DATA)),
                      stats={"floors": len(B["levels"]), "rooms": rooms, "routable": routable}))
        b.published_version = number
        s.commit()
        return {"ok": True, "version": number, "rooms": rooms, "routable": routable}


@app.post("/api/buildings/{bid}/unpublish")
def unpublish(bid: str):
    with Session() as s:
        b = get_building(s, bid)
        b.published_version = None
        for T in (Space, Door, Shaft):
            s.execute(delete(T).where(T.building_id == bid))
        s.commit()
        return {"ok": True}


@app.get("/api/search")
def search(q: str = "", limit: int = 30):
    """Find published rooms by number, across every building."""
    q = q.strip()
    if not q:
        return []
    with Session() as s:
        like = q.replace("%", "").replace("_", "") + "%"
        rows = s.execute(select(Space, Building.name).join(Building, Building.id == Space.building_id)
                         .where(Space.room_id.ilike(like), Space.type.not_in(["elevator", "shaft"]))
                         .order_by(Space.room_id).limit(max(1, min(limit, 100)))).all()
        return [{"building": sp.building_id, "building_name": name, "floor": sp.floor_name, "room": sp.room_id,
                 "type": sp.type, "use": sp.use, "reachable": sp.reachable} for sp, name in rows]


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
