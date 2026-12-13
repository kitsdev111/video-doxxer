"""Global historical ADS-B archive fetcher & Parquet/DuckDB indexer (adsb.lol)."""

from __future__ import annotations

import gzip
import io
import json
import subprocess
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import duckdb
import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from videodoxxer.config import get_adsb_cache_dir
from videodoxxer.data.aircraft_db import classify_aircraft, is_propeller_aircraft
from videodoxxer.search.models import BoundingBox

KTS_TO_MPS = 0.514444
FT_TO_M = 0.3048


@dataclass
class FlightSegment:
    segment_id: str
    icao: str
    callsign: str
    type_code: str
    category: str
    is_prop: bool
    t_start: float     # seconds since UTC midnight [0, 86400+)
    t_end: float
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    mean_gs_mps: float
    times: np.ndarray  # float64 (N,)
    lats: np.ndarray   # float64 (N,)
    lons: np.ndarray   # float64 (N,)
    alts_m: np.ndarray # float64 (N,)
    gs_mps: np.ndarray # float64 (N,)
    tracks_deg: np.ndarray  # float64 (N,)


def _date_to_tag_candidates(date_utc: str) -> tuple[int, list[str]]:
    dt = datetime.strptime(date_utc, "%Y-%m-%d")
    dot_date = dt.strftime("%Y.%m.%d")
    tags = [
        f"v{dot_date}-planes-readsb-prod-0",
        f"v{dot_date}-planes-readsb-staging-0",
    ]
    return dt.year, tags


def resolve_adsb_release_assets(date_utc: str) -> list[str]:
    """Query GitHub releases API (unauthenticated, free) for adsb.lol daily tar assets."""
    year, tags = _date_to_tag_candidates(date_utc)
    repo = f"adsblol/globe_history_{year}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "videodoxxer/0.1"}

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for tag in tags:
            api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
            resp = client.get(api_url, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                assets = data.get("assets", [])
                tar_urls = sorted(
                    [
                        a["browser_download_url"]
                        for a in assets
                        if ".tar" in a.get("name", "")
                    ]
                )
                if tar_urls:
                    return tar_urls

        # Check latest available release to give a helpful message (e.g. for today's date)
        latest_hint = ""
        try:
            r_list = client.get(
                f"https://api.github.com/repos/{repo}/releases?per_page=3", headers=headers
            )
            if r_list.status_code == 200 and r_list.json():
                latest_tag = r_list.json()[0].get("tag_name", "")
                if latest_tag.startswith("v"):
                    latest_date = latest_tag[1:11].replace(".", "-")
                    latest_hint = (
                        f" Daily archives are published after the UTC day ends; "
                        f"latest available date in {repo} is {latest_date}."
                    )
        except Exception:
            pass

    raise RuntimeError(
        f"Could not find adsb.lol globe_history release for {date_utc} in {repo}.{latest_hint}"
    )


def download_adsb_day(
    date_utc: str,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[Path]:
    """Download daily split tar files from adsb.lol GitHub releases (cached locally)."""
    cache_dir = (cache_dir or get_adsb_cache_dir()) / date_utc
    cache_dir.mkdir(parents=True, exist_ok=True)

    urls = resolve_adsb_release_assets(date_utc)
    paths: list[Path] = []

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for url in urls:
            fname = url.split("/")[-1]
            dest = cache_dir / fname
            paths.append(dest)
            if dest.exists() and dest.stat().st_size > 1024 * 1024:
                if progress_cb:
                    progress_cb(f"Using cached {fname}")
                continue
            if progress_cb:
                progress_cb(f"Downloading {fname}...")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with client.stream("GET", url) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
            tmp.replace(dest)
    return sorted(paths)


def _parse_trace_json(raw_bytes: bytes, day_midnight_epoch: float) -> list[FlightSegment]:
    """Parse a single readsb trace_full_*.json (optionally gzipped) into FlightSegments."""
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    data = json.loads(raw_bytes)
    icao = str(data.get("icao", "")).upper()
    type_code = str(data.get("t", "") or "").upper()
    callsign = str(data.get("r", "") or data.get("callsign", "") or icao).strip()
    base_ts = float(data.get("timestamp", day_midnight_epoch))
    trace = data.get("trace", [])
    if not trace or len(trace) < 4:
        return []

    cat = classify_aircraft(type_code)
    is_prop = is_propeller_aircraft(type_code, include_unknown=True)

    # Extract valid position points: [dt_sec, lat, lon, alt_baro, gs_kts, track, ...]
    pts: list[tuple[float, float, float, float, float, float]] = []
    for row in trace:
        if len(row) < 6:
            continue
        dt_off, lat, lon, alt_ft, gs_kts, trk = row[0], row[1], row[2], row[3], row[4], row[5]
        if lat is None or lon is None or gs_kts is None:
            continue
        if alt_ft in (None, "ground"):
            alt_m = 0.0
        else:
            try:
                alt_m = float(alt_ft) * FT_TO_M
            except (TypeError, ValueError):
                alt_m = 0.0
        t_sec = (base_ts + float(dt_off)) - day_midnight_epoch
        pts.append((t_sec, float(lat), float(lon), alt_m, float(gs_kts) * KTS_TO_MPS, float(trk or 0.0)))

    if len(pts) < 4:
        return []

    # Split into continuous flight segments on >180 s gaps
    segments: list[FlightSegment] = []
    seg_start = 0
    seg_idx = 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or (pts[i][0] - pts[i - 1][0]) > 180.0:
            chunk = pts[seg_start:i]
            if len(chunk) >= 4 and (chunk[-1][0] - chunk[0][0]) >= 20.0:
                arr = np.asarray(chunk, dtype=np.float64)
                mean_gs = float(np.mean(arr[:, 4]))
                if mean_gs >= 15.0:  # ignore stationary ground traffic
                    segments.append(
                        FlightSegment(
                            segment_id=f"{icao}_{seg_idx}",
                            icao=icao,
                            callsign=callsign,
                            type_code=type_code,
                            category=cat,
                            is_prop=is_prop,
                            t_start=float(arr[0, 0]),
                            t_end=float(arr[-1, 0]),
                            min_lat=float(np.min(arr[:, 1])),
                            max_lat=float(np.max(arr[:, 1])),
                            min_lon=float(np.min(arr[:, 2])),
                            max_lon=float(np.max(arr[:, 2])),
                            mean_gs_mps=mean_gs,
                            times=arr[:, 0],
                            lats=arr[:, 1],
                            lons=arr[:, 2],
                            alts_m=arr[:, 3],
                            gs_mps=arr[:, 4],
                            tracks_deg=arr[:, 5],
                        )
                    )
                    seg_idx += 1
            seg_start = i
    return segments


class _MultiPartStream(io.RawIOBase):
    """Stream concatenated split tar files (.tar.aa, .tar.ab, ...) without duplicating on disk."""

    def __init__(self, paths: list[Path]):
        self._paths = list(paths)
        self._idx = 0
        self._fh = open(self._paths[0], "rb") if self._paths else None

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        if self._fh is None:
            return 0
        total = 0
        mv = memoryview(b)
        while total < len(mv):
            n = self._fh.readinto(mv[total:])
            if n and n > 0:
                total += n
            else:
                self._fh.close()
                self._idx += 1
                if self._idx >= len(self._paths):
                    self._fh = None
                    break
                self._fh = open(self._paths[self._idx], "rb")
        return total


def index_adsb_tar_to_parquet(
    date_utc: str,
    tar_parts: list[Path],
    out_parquet: Path,
    bbox: Optional[BoundingBox] = None,
    prop_only: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Stream-parse adsb.lol split tar files into a compact Parquet index."""
    dt = datetime.strptime(date_utc, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    day_midnight = dt.timestamp()

    schema = pa.schema([
        ("segment_id", pa.string()),
        ("icao", pa.string()),
        ("callsign", pa.string()),
        ("type_code", pa.string()),
        ("category", pa.string()),
        ("is_prop", pa.bool_()),
        ("t_start", pa.float64()),
        ("t_end", pa.float64()),
        ("min_lat", pa.float64()),
        ("max_lat", pa.float64()),
        ("min_lon", pa.float64()),
        ("max_lon", pa.float64()),
        ("mean_gs_mps", pa.float64()),
        ("times", pa.list_(pa.float64())),
        ("lats", pa.list_(pa.float64())),
        ("lons", pa.list_(pa.float64())),
        ("alts_m", pa.list_(pa.float64())),
        ("gs_mps", pa.list_(pa.float64())),
        ("tracks_deg", pa.list_(pa.float64())),
    ])

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = out_parquet.with_suffix(".parquet.part")
    writer = pq.ParquetWriter(tmp_parquet, schema, compression="zstd")

    batch: list[FlightSegment] = []
    count_files = 0
    count_segs = 0

    def flush_batch() -> None:
        nonlocal batch, count_segs
        if not batch:
            return
        table = pa.table(
            {
                "segment_id": [s.segment_id for s in batch],
                "icao": [s.icao for s in batch],
                "callsign": [s.callsign for s in batch],
                "type_code": [s.type_code for s in batch],
                "category": [s.category for s in batch],
                "is_prop": [s.is_prop for s in batch],
                "t_start": [s.t_start for s in batch],
                "t_end": [s.t_end for s in batch],
                "min_lat": [s.min_lat for s in batch],
                "max_lat": [s.max_lat for s in batch],
                "min_lon": [s.min_lon for s in batch],
                "max_lon": [s.max_lon for s in batch],
                "mean_gs_mps": [s.mean_gs_mps for s in batch],
                "times": [s.times.tolist() for s in batch],
                "lats": [s.lats.tolist() for s in batch],
                "lons": [s.lons.tolist() for s in batch],
                "alts_m": [s.alts_m.tolist() for s in batch],
                "gs_mps": [s.gs_mps.tolist() for s in batch],
                "tracks_deg": [s.tracks_deg.tolist() for s in batch],
            },
            schema=schema,
        )
        writer.write_table(table)
        count_segs += len(batch)
        batch = []

    raw_stream = io.BufferedReader(_MultiPartStream(tar_parts), buffer_size=4 * 1024 * 1024)
    with tarfile.open(fileobj=raw_stream, mode="r|*") as tf:
        for member in tf:
            if not member.isfile() or "trace_full_" not in member.name:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read()
            count_files += 1
            try:
                segs = _parse_trace_json(raw, day_midnight)
            except Exception:
                continue
            for seg in segs:
                if prop_only and not seg.is_prop:
                    continue
                if bbox is not None:
                    if (
                        seg.max_lat < bbox.min_lat
                        or seg.min_lat > bbox.max_lat
                        or seg.max_lon < bbox.min_lon
                        or seg.min_lon > bbox.max_lon
                    ):
                        continue
                batch.append(seg)
            if len(batch) >= 1000:
                flush_batch()
                if progress_cb:
                    progress_cb(f"Indexed {count_files} aircraft, {count_segs} segments...")

    flush_batch()
    writer.close()
    tmp_parquet.replace(out_parquet)
    if progress_cb:
        progress_cb(f"Finished indexing {count_segs} flight segments to {out_parquet.name}")
    return out_parquet


def ensure_adsb_parquet(
    date_utc: str,
    bbox: Optional[BoundingBox] = None,
    prop_only: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Ensure a Parquet index exists for `date_utc` (downloads & indexes if missing)."""
    cache_dir = get_adsb_cache_dir()
    global_pq = cache_dir / f"{date_utc}_global.parquet"
    if global_pq.exists():
        return global_pq

    tar_parts = download_adsb_day(date_utc, cache_dir=cache_dir, progress_cb=progress_cb)
    # Index globally (all prop/unknown tracks, or filtered if user prefers)
    return index_adsb_tar_to_parquet(
        date_utc=date_utc,
        tar_parts=tar_parts,
        out_parquet=global_pq,
        bbox=None,
        prop_only=prop_only,
        progress_cb=progress_cb,
    )


def query_segments_duckdb(
    parquet_path: Path,
    speed_min_mps: float,
    speed_max_mps: float,
    bbox: Optional[BoundingBox] = None,
    t_min_sec: Optional[float] = None,
    t_max_sec: Optional[float] = None,
    prop_only: bool = True,
) -> list[FlightSegment]:
    """Query matching flight segments from Parquet using DuckDB."""
    con = duckdb.connect(":memory:")
    clauses = [
        f"mean_gs_mps BETWEEN {float(speed_min_mps)} AND {float(speed_max_mps)}"
    ]
    if prop_only:
        clauses.append("is_prop = TRUE")
    if bbox is not None:
        pad = 0.25  # ~25 km buffer for aircraft passing near bbox edge
        clauses.append(f"max_lat >= {bbox.min_lat - pad} AND min_lat <= {bbox.max_lat + pad}")
        clauses.append(f"max_lon >= {bbox.min_lon - pad} AND min_lon <= {bbox.max_lon + pad}")
    if t_min_sec is not None and t_max_sec is not None:
        clauses.append(f"t_end >= {float(t_min_sec)} AND t_start <= {float(t_max_sec)}")

    where_sql = " AND ".join(clauses)
    sql = f"SELECT * FROM read_parquet('{parquet_path.as_posix()}') WHERE {where_sql}"
    rows = con.execute(sql).fetchall()
    cols = [d[0] for d in con.description]
    con.close()

    out: list[FlightSegment] = []
    for r in rows:
        d = dict(zip(cols, r))
        out.append(
            FlightSegment(
                segment_id=d["segment_id"],
                icao=d["icao"],
                callsign=d["callsign"],
                type_code=d["type_code"],
                category=d["category"],
                is_prop=bool(d["is_prop"]),
                t_start=float(d["t_start"]),
                t_end=float(d["t_end"]),
                min_lat=float(d["min_lat"]),
                max_lat=float(d["max_lat"]),
                min_lon=float(d["min_lon"]),
                max_lon=float(d["max_lon"]),
                mean_gs_mps=float(d["mean_gs_mps"]),
                times=np.asarray(d["times"], dtype=np.float64),
                lats=np.asarray(d["lats"], dtype=np.float64),
                lons=np.asarray(d["lons"], dtype=np.float64),
                alts_m=np.asarray(d["alts_m"], dtype=np.float64),
                gs_mps=np.asarray(d["gs_mps"], dtype=np.float64),
                tracks_deg=np.asarray(d["tracks_deg"], dtype=np.float64),
            )
        )
    return out
