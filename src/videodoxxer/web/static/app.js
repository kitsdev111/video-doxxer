let sessionId = null;
let specData = null;
let events = [];
let curveOverlays = {};

const canvas = document.getElementById("specCanvas");
const ctx = canvas.getContext("2d");

// Initialize Leaflet map (OpenStreetMap free tiles)
const map = L.map("map").setView([25.0, 0.0], 2);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "&copy; OpenStreetMap contributors",
}).addTo(map);
const markersLayer = L.layerGroup().addTo(map);

// Default date = 2 days ago (latest complete adsb.lol archive)
const d = new Date(Date.now() - 2 * 86400 * 1000);
document.getElementById("dateInput").value = d.toISOString().slice(0, 10);

document.getElementById("scopeMode").addEventListener("change", (e) => {
  document.getElementById("bboxFields").classList.toggle("hidden", e.target.value !== "bbox");
});

document.getElementById("useMapBboxBtn").addEventListener("click", () => {
  const b = map.getBounds();
  document.getElementById("minLat").value = b.getSouth().toFixed(3);
  document.getElementById("maxLat").value = b.getNorth().toFixed(3);
  document.getElementById("minLon").value = b.getWest().toFixed(3);
  document.getElementById("maxLon").value = b.getEast().toFixed(3);
});

function viridisLike(v) {
  // v in [0, 255]
  const t = v / 255.0;
  const r = Math.round(Math.min(255, Math.max(0, 255 * Math.pow(t, 1.5))));
  const g = Math.round(Math.min(255, Math.max(0, 255 * Math.sin(t * Math.PI * 0.85))));
  const b = Math.round(Math.min(255, Math.max(0, 180 * (1 - t) + 60)));
  return [r, g, b];
}

function drawSpectrogram() {
  if (!specData) return;
  const { times, freqs, z } = specData;
  const F = freqs.length;
  const T = times.length;
  const W = canvas.width;
  const H = canvas.height;

  const off = document.createElement("canvas");
  off.width = T;
  off.height = F;
  const octx = off.getContext("2d");
  const img = octx.createImageData(T, F);
  for (let fi = 0; fi < F; fi++) {
    const row = z[F - 1 - fi]; // invert Y so high freqs are at top
    for (let ti = 0; ti < T; ti++) {
      const [r, g, b] = viridisLike(row[ti]);
      const idx = (fi * T + ti) * 4;
      img.data[idx] = r;
      img.data[idx + 1] = g;
      img.data[idx + 2] = b;
      img.data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(off, 0, 0, W, H);

  // Overlay Doppler curves
  const tMin = times[0], tMax = times[T - 1];
  const fMin = freqs[0], fMax = freqs[F - 1];
  const colors = ["#10b981", "#f59e0b", "#ec4899", "#38bdf8"];

  events.forEach((ev, idx) => {
    const pts = curveOverlays[ev.id];
    if (!pts || pts.length === 0) return;
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = ((p.t - tMin) / Math.max(1e-6, tMax - tMin)) * W;
      const y = (1 - (p.f - fMin) / Math.max(1e-6, fMax - fMin)) * H;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Label
    const cx = ((ev.t_cpa_sec - tMin) / Math.max(1e-6, tMax - tMin)) * W;
    const cy = (1 - (ev.f0_hz - fMin) / Math.max(1e-6, fMax - fMin)) * H;
    ctx.fillStyle = colors[idx % colors.length];
    ctx.font = "bold 12px sans-serif";
    ctx.fillText(ev.id, Math.max(4, cx - 10), Math.max(14, cy - 8));
  });
}

async function refreshCurveOverlay(ev) {
  const res = await fetch("/api/curve-preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(ev),
  });
  const data = await res.json();
  curveOverlays[ev.id] = data.points || [];
  drawSpectrogram();
}

function renderEvents() {
  const container = document.getElementById("eventsList");
  if (events.length === 0) {
    container.innerHTML = '<p class="muted">No events yet. Click "+ Add Manual Event" to place one.</p>';
    document.getElementById("searchBtn").disabled = true;
    return;
  }
  document.getElementById("searchBtn").disabled = false;
  container.innerHTML = "";
  events.forEach((ev, idx) => {
    const div = document.createElement("div");
    div.className = "event-item";
    div.innerHTML = `
      <div class="event-top">
        <strong>${ev.id} — SNR: ${ev.snr_db} dB</strong>
        <button class="btn small danger" data-del="${idx}">Remove</button>
      </div>
      <div class="event-sliders">
        <label>f0: <span id="lbl_f0_${idx}">${ev.f0_hz}</span> Hz
          <input type="range" min="40" max="500" step="0.5" value="${ev.f0_hz}" data-idx="${idx}" data-field="f0_hz" />
        </label>
        <label>Speed: <span id="lbl_v_${idx}">${ev.speed_mps}</span> m/s
          <input type="range" min="30" max="240" step="1" value="${ev.speed_mps}" data-idx="${idx}" data-field="speed_mps" />
        </label>
        <label>Slant Range: <span id="lbl_d_${idx}">${ev.slant_range_m}</span> m
          <input type="range" min="200" max="15000" step="50" value="${ev.slant_range_m}" data-idx="${idx}" data-field="slant_range_m" />
        </label>
        <label>t_CPA: <span id="lbl_t_${idx}">${ev.t_cpa_sec}</span> s
          <input type="range" min="0" max="${specData ? specData.duration_sec : 600}" step="0.5" value="${ev.t_cpa_sec}" data-idx="${idx}" data-field="t_cpa_sec" />
        </label>
      </div>
    `;
    container.appendChild(div);
    refreshCurveOverlay(ev);
  });

  container.querySelectorAll("input[type=range]").forEach((inp) => {
    inp.addEventListener("input", async (e) => {
      const i = parseInt(e.target.dataset.idx, 10);
      const f = e.target.dataset.field;
      const val = parseFloat(e.target.value);
      events[i][f] = val;
      if (f === "t_cpa_sec") {
        events[i].t_start_sec = Math.max(0, val - 18);
        events[i].t_end_sec = val + 18;
      }
      const mapLbl = { f0_hz: "f0", speed_mps: "v", slant_range_m: "d", t_cpa_sec: "t" };
      document.getElementById(`lbl_${mapLbl[f]}_${i}`).textContent = val;
      await refreshCurveOverlay(events[i]);
    });
  });

  container.querySelectorAll("[data-del]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const i = parseInt(e.target.dataset.del, 10);
      delete curveOverlays[events[i].id];
      events.splice(i, 1);
      renderEvents();
      drawSpectrogram();
    });
  });
}

document.getElementById("addEventBtn").addEventListener("click", () => {
  const dur = specData ? specData.duration_sec : 60;
  const id = `E${events.length + 1}`;
  events.push({
    id,
    t_cpa_sec: Math.round(dur * 0.5),
    f0_hz: 110.0,
    speed_mps: 95.0,
    slant_range_m: 2500.0,
    t_start_sec: Math.max(0, dur * 0.5 - 18),
    t_end_sec: Math.min(dur, dur * 0.5 + 18),
    confidence: 0.7,
    harmonics: [1, 2],
    snr_db: 0.0,
  });
  renderEvents();
});

document.getElementById("ingestBtn").addEventListener("click", async () => {
  const fileEl = document.getElementById("fileInput");
  const urlVal = document.getElementById("urlInput").value.trim();
  const statusEl = document.getElementById("ingestStatus");

  if (!fileEl.files.length && !urlVal) {
    statusEl.textContent = "Please choose a file or enter a video URL.";
    return;
  }

  const fd = new FormData();
  if (fileEl.files.length) fd.append("file", fileEl.files[0]);
  else fd.append("url", urlVal);

  statusEl.textContent = "Extracting audio & computing high-res spectrogram...";
  document.getElementById("ingestBtn").disabled = true;

  try {
    const res = await fetch("/api/ingest", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ingest failed");
    sessionId = data.session_id;
    specData = data.spectrogram;
    events = data.events || [];
    curveOverlays = {};
    document.getElementById("addEventBtn").disabled = false;

    const meta = data.metadata || {};
    let metaMsg = "";
    if (document.getElementById("useMetadata").checked && meta.date_utc) {
      document.getElementById("dateInput").value = meta.date_utc;
      if (meta.time_window_utc && meta.time_window_utc.length === 2) {
        document.getElementById("timeStartInput").value = meta.time_window_utc[0];
        document.getElementById("timeEndInput").value = meta.time_window_utc[1];
      }
      metaMsg = ` | Metadata UTC: ${meta.creation_time_utc || meta.date_utc}`;
    }

    statusEl.textContent = `Loaded ${specData.duration_sec}s audio. Detected ${events.length} candidate flyby(s).${metaMsg}`;
    drawSpectrogram();
    renderEvents();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    document.getElementById("ingestBtn").disabled = false;
  }
});

document.getElementById("searchBtn").addEventListener("click", async () => {
  const dateUtc = document.getElementById("dateInput").value;
  if (!dateUtc || !sessionId || events.length === 0) return;

  let bbox = null;
  if (document.getElementById("scopeMode").value === "bbox") {
    bbox = {
      min_lat: parseFloat(document.getElementById("minLat").value),
      max_lat: parseFloat(document.getElementById("maxLat").value),
      min_lon: parseFloat(document.getElementById("minLon").value),
      max_lon: parseFloat(document.getElementById("maxLon").value),
    };
  }

  const ts = document.getElementById("timeStartInput").value.trim();
  const te = document.getElementById("timeEndInput").value.trim();
  const timeWindow = ts && te ? [ts, te] : null;

  const config = {
    date_utc: dateUtc,
    bbox,
    time_window_utc: timeWindow,
    use_dem: document.getElementById("useDem").checked,
    use_weather: document.getElementById("useWeather").checked,
    apply_silence_rule: document.getElementById("useSilence").checked,
    prop_only: document.getElementById("propOnly").checked,
  };

  const logsEl = document.getElementById("jobLogs");
  logsEl.classList.remove("hidden");
  logsEl.textContent = "Submitting job...";
  document.getElementById("searchBtn").disabled = true;

  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, events, config }),
    });
    const { job_id } = await res.json();

    const poll = setInterval(async () => {
      const jr = await fetch(`/api/jobs/${job_id}`);
      const job = await jr.json();
      logsEl.textContent = (job.logs || []).join("\n");
      logsEl.scrollTop = logsEl.scrollHeight;
      if (job.status === "completed") {
        clearInterval(poll);
        document.getElementById("searchBtn").disabled = false;
        renderResults(job.result);
      } else if (job.status === "failed") {
        clearInterval(poll);
        document.getElementById("searchBtn").disabled = false;
      }
    }, 1500);
  } catch (err) {
    logsEl.textContent = `Error: ${err.message}`;
    document.getElementById("searchBtn").disabled = false;
  }
});

function renderResults(result) {
  markersLayer.clearLayers();
  const listEl = document.getElementById("resultsList");
  listEl.innerHTML = "";

  const cands = result.candidates || [];
  if (cands.length === 0) {
    listEl.innerHTML = '<p class="muted">No matching flight corridors found for that date/filters.</p>';
    return;
  }

  // Render heatmap points
  const hm = result.heatmap || [];
  if (hm.length > 0) {
    const scores = hm.map((p) => p.score);
    const sMin = Math.min(...scores);
    const sMax = Math.max(...scores);
    hm.forEach((p) => {
      const norm = (p.score - sMin) / Math.max(1e-6, sMax - sMin);
      if (norm < 0.35) return;
      L.circle([p.lat, p.lon], {
        radius: 90,
        stroke: false,
        fillColor: norm > 0.8 ? "#ef4444" : "#f59e0b",
        fillOpacity: 0.18 + norm * 0.35,
      }).addTo(markersLayer);
    });
  }

  cands.forEach((c) => {
    const marker = L.marker([c.lat, c.lon]).addTo(markersLayer);
    marker.bindPopup(
      `<strong>Rank #${c.rank}</strong> (Score: ${c.score})<br/>` +
      `Flights: ${c.matched_flights.join(", ")} (${c.matched_types.join(", ")})<br/>` +
      `UTC Start: ${c.estimated_start_utc}<br/>Elev: ${c.ground_elev_m} m`
    );

    const row = document.createElement("div");
    row.className = "result-row";
    row.innerHTML = `
      <div>
        <strong>#${c.rank}</strong> (${c.lat.toFixed(4)}, ${c.lon.toFixed(4)})
        <span class="muted">• ${c.matched_flights.join(" + ")}</span>
      </div>
      <div>
        <span>Score ${c.score}</span>
        <a href="https://maps.google.com/?q=${c.lat},${c.lon}" target="_blank" style="margin-left:8px;color:#60a5fa;">Map ↗</a>
      </div>
    `;
    row.addEventListener("click", () => {
      map.setView([c.lat, c.lon], 14);
      marker.openPopup();
    });
    listEl.appendChild(row);
  });

  map.setView([cands[0].lat, cands[0].lon], 13);
}
