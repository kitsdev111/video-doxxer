"""VideoDoxxer CLI (Typer) for Linux, Windows, Oracle Cloud, and Google Colab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn

from videodoxxer.audio.doppler import detect_doppler_events
from videodoxxer.audio.extract import (
    download_video_audio,
    extract_audio_to_wav,
    extract_media_metadata,
    load_audio,
)
from videodoxxer.audio.spectrogram import compute_spectrogram
from videodoxxer.config import get_uploads_dir
from videodoxxer.data.adsb import ensure_adsb_parquet
from videodoxxer.search.engine import run_geolocation_search
from videodoxxer.search.models import BoundingBox, DopplerEvent, SearchConfig

app = typer.Typer(
    name="videodoxxer",
    help="Global passive acoustic aircraft Doppler geolocation (100% free public data).",
    no_args_is_help=True,
)


def _load_spec_from_input(media: str):
    meta: dict = {}
    if media.startswith(("http://", "https://")):
        typer.echo(f"Downloading audio from URL: {media}")
        wav = download_video_audio(media, get_uploads_dir())
    else:
        p = Path(media).expanduser().resolve()
        meta = extract_media_metadata(p)
        wav = extract_audio_to_wav(p, get_uploads_dir() / f"{p.stem}.4000hz.wav")
    samples, sr = load_audio(wav)
    return compute_spectrogram(samples, sample_rate=sr), meta


@app.command()
def detect(
    media: str = typer.Argument(..., help="Path to local video/audio file or web video URL"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Save detected events JSON"),
    min_snr: float = typer.Option(2.5, "--min-snr", help="Minimum ridge SNR in dB"),
):
    """Extract audio and automatically detect aircraft Doppler flyby curves."""
    spec, meta = _load_spec_from_input(media)
    if meta.get("creation_time_utc"):
        typer.echo(f"Metadata creation_time (UTC): {meta['creation_time_utc']}")
    events = detect_doppler_events(spec, min_snr_db=min_snr)
    if not events:
        typer.echo("No aircraft Doppler curves detected automatically. Try lowering --min-snr or use the Web UI.")
        raise typer.Exit(code=1)

    for ev in events:
        typer.echo(
            f"[{ev.id}] t_CPA={ev.t_cpa_sec:7.2f}s | f0={ev.f0_hz:6.2f}Hz | "
            f"v={ev.speed_mps:5.1f}m/s | d={ev.slant_range_m:6.0f}m | SNR={ev.snr_db:4.1f}dB"
        )

    if out is not None:
        out.write_text(json.dumps([e.model_dump() for e in events], indent=2))
        typer.echo(f"Saved {len(events)} events to {out}")


@app.command("fetch-adsb")
def fetch_adsb(
    date: str = typer.Argument(..., help="UTC date in YYYY-MM-DD"),
    all_aircraft: bool = typer.Option(False, "--all", help="Include jets (default: propeller/unknown only)"),
):
    """Download and index a full day of global ADS-B flight tracks from adsb.lol."""
    pq = ensure_adsb_parquet(date, prop_only=not all_aircraft, progress_cb=typer.echo)
    typer.echo(f"Ready: {pq}")


@app.command()
def search(
    media: str = typer.Argument(..., help="Path to local video/audio file or URL"),
    date: Optional[str] = typer.Option(
        None, "--date", "-d", help="Recording date (YYYY-MM-DD UTC). Omit to pull from video metadata."
    ),
    from_metadata: bool = typer.Option(
        True, "--from-metadata/--no-from-metadata", help="Pull date & UTC time window from video metadata when available"
    ),
    bbox: Optional[str] = typer.Option(
        None, "--bbox", help="Optional region filter: min_lat,min_lon,max_lat,max_lon (omit for global)"
    ),
    time_window: Optional[str] = typer.Option(
        None, "--time-window", help="Optional UTC start window: HH:MM:SS,HH:MM:SS"
    ),
    events_file: Optional[Path] = typer.Option(None, "--events", help="Optional pre-detected events JSON"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Save SearchResult JSON"),
    no_dem: bool = typer.Option(False, "--no-dem", help="Disable global DEM elevation lookup"),
    no_weather: bool = typer.Option(False, "--no-weather", help="Disable Open-Meteo wind correction"),
    no_silence: bool = typer.Option(False, "--no-silence", help="Disable silence constraint penalty"),
):
    """Run global or regional acoustic Doppler geolocation search."""
    spec, meta = _load_spec_from_input(media)

    resolved_date = date
    if not resolved_date and from_metadata:
        resolved_date = meta.get("date_utc")
    if not resolved_date:
        raise typer.BadParameter("Provide --date YYYY-MM-DD (no creation_time found in video metadata).")

    if events_file is not None:
        raw = json.loads(events_file.read_text())
        events = [DopplerEvent(**e) for e in raw]
    else:
        events = detect_doppler_events(spec)

    if not events:
        typer.echo("No Doppler events found. Provide --events JSON or use the Web UI to mark curves.")
        raise typer.Exit(code=1)

    parsed_bbox = None
    if bbox:
        parts = [float(x.strip()) for x in bbox.split(",")]
        if len(parts) != 4:
            raise typer.BadParameter("bbox must be min_lat,min_lon,max_lat,max_lon")
        parsed_bbox = BoundingBox(min_lat=parts[0], min_lon=parts[1], max_lat=parts[2], max_lon=parts[3])

    parsed_tw = None
    if time_window:
        tparts = [x.strip() for x in time_window.split(",")]
        if len(tparts) != 2:
            raise typer.BadParameter("time-window must be HH:MM:SS,HH:MM:SS")
        parsed_tw = (tparts[0], tparts[1])
    elif from_metadata and meta.get("time_window_utc"):
        tw = meta["time_window_utc"]
        parsed_tw = (tw[0], tw[1])
        typer.echo(f"Using metadata UTC date={resolved_date}, time_window={parsed_tw[0]}..{parsed_tw[1]}")

    cfg = SearchConfig(
        date_utc=resolved_date,
        bbox=parsed_bbox,
        time_window_utc=parsed_tw,
        use_dem=not no_dem,
        use_weather=not no_weather,
        apply_silence_rule=not no_silence,
    )
    result = run_geolocation_search(spec, events, cfg, progress_cb=typer.echo)

    typer.echo(f"\n=== Top Candidates ({'GLOBAL' if result.global_mode else 'BOUNDED'}) ===")
    for c in result.candidates[:10]:
        typer.echo(
            f"#{c.rank:2d} | ({c.lat:9.5f}, {c.lon:10.5f}) | elev={c.ground_elev_m:5.0f}m | "
            f"score={c.score:6.2f} | flights={','.join(c.matched_flights)} ({','.join(c.matched_types)}) | "
            f"start={c.estimated_start_utc}"
        )

    if out is not None:
        out.write_text(result.model_dump_json(indent=2))
        typer.echo(f"\nSaved full result to {out}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", help="Bind port"),
):
    """Start the VideoDoxxer Web UI server."""
    typer.echo(f"Starting VideoDoxxer Web UI on http://{host}:{port}")
    uvicorn.run("videodoxxer.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
