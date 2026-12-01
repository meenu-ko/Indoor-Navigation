"""Database tables for the Wayfinder service.

By default this is one SQLite file (data/wayfinder.db). To move to Postgres or Supabase,
set the DATABASE_URL environment variable, e.g.
    postgresql+psycopg://user:password@host:5432/wayfinder
and nothing else changes: the tables below are created on first start.
"""
import datetime as dt
import os
from pathlib import Path

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATA = Path(os.environ.get("WAYFINDER_DATA", Path(__file__).parent / "data")).resolve()
DATA.mkdir(parents=True, exist_ok=True)
URL = os.environ.get("DATABASE_URL", f"sqlite:///{DATA / 'wayfinder.db'}")

engine = create_engine(URL, connect_args={"check_same_thread": False} if URL.startswith("sqlite") else {})
Session = sessionmaker(engine, expire_on_commit=False)


def now():
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class Building(Base):
    """One uploaded floorplan PDF. `status` follows the draft; publishing is tracked separately."""
    __tablename__ = "buildings"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)      # short name used in file names and links
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default="parsing")  # parsing | building | review | failed
    message: Mapped[str] = mapped_column(Text, default="")
    scale: Mapped[str] = mapped_column(String(40), default="auto")      # what the uploader chose
    scale_used: Mapped[str | None] = mapped_column(String(40), nullable=True)   # what "auto" settled on
    ground: Mapped[str | None] = mapped_column(String(10), nullable=True)
    pages: Mapped[int] = mapped_column(Integer, default=0)
    undone: Mapped[int] = mapped_column(Integer, default=0)            # applied corrections removed since the last build
    built_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    published_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Floor(Base):
    """One PDF page. `scale` is set only when a person corrected it in the editor."""
    __tablename__ = "floors"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer)
    key: Mapped[str | None] = mapped_column(String(10), nullable=True)          # B, 1, 2, 7M ...
    name: Mapped[str | None] = mapped_column(String(60), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")           # queued | parsing | parsed | failed
    message: Mapped[str] = mapped_column(Text, default="")
    scale: Mapped[str | None] = mapped_column(String(40), nullable=True)
    ft_per_pt: Mapped[float | None] = mapped_column(Float, nullable=True)
    stats: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class Edit(Base):
    """A correction made in the review editor. Kept apart from the parser's output."""
    __tablename__ = "edits"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    op: Mapped[str] = mapped_column(String(20))                # label | door | wall | link | dismiss
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    data: Mapped[dict] = mapped_column(JSON)
    applied: Mapped[bool | None] = mapped_column(Boolean, nullable=True)       # None until the next build
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Job(Base):
    """Work for the background worker: parse pages (then build), or build only."""
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))              # parse | build
    pages: Mapped[list | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")          # queued | running | done | failed
    message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Version(Base):
    """A published snapshot of a building. Navigation only ever reads published versions."""
    __tablename__ = "versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    path: Mapped[str] = mapped_column(String(300))             # the routing file, relative to the data folder
    stats: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Space(Base):
    """A room, hallway, stair or elevator stop of the published version: what people search."""
    __tablename__ = "spaces"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    floor_key: Mapped[str] = mapped_column(String(10))
    floor_name: Mapped[str] = mapped_column(String(60))
    room_id: Mapped[str | None] = mapped_column(String(60), index=True, nullable=True)
    type: Mapped[str] = mapped_column(String(20))
    use: Mapped[str | None] = mapped_column(String(120), nullable=True)
    sqft: Mapped[int] = mapped_column(Integer, default=0)
    reachable: Mapped[bool] = mapped_column(Boolean, default=False)
    x_ft: Mapped[float] = mapped_column(Float, default=0)      # label position in the building's own frame
    y_ft: Mapped[float] = mapped_column(Float, default=0)


class Door(Base):
    __tablename__ = "doors"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    floor_key: Mapped[str] = mapped_column(String(10))
    x_ft: Mapped[float] = mapped_column(Float)
    y_ft: Mapped[float] = mapped_column(Float)


class Shaft(Base):
    """A stairwell or elevator and the floors it joins."""
    __tablename__ = "shafts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    name: Mapped[str] = mapped_column(String(60))
    floors: Mapped[str] = mapped_column(String(200))           # "B,1,2,3"


Base.metadata.create_all(engine)
