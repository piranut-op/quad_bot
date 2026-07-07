"""Mission report - self-contained HTML written to /reports on mission end.

Contains: summary, waypoint table with reached times, inspection snapshots (with
detected marker IDs), the path plot over the occupancy map, the full event log,
and battery usage. Images are embedded as base64 so the file opens standalone.
Returned value is the URL path the Flask server serves ("/reports/<file>").
"""
import os
import base64
import time
import html
import numpy as np
import cv2

from .config import CFG, abspath


def _b64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except OSError:
        return None


def _path_plot(mission, si):
    """Occupancy grid + trail + planned path + waypoints -> base64 PNG."""
    mp = si.mapper
    ws = mp.web_state(si)
    ext = [mp.xmin, mp.xmax, mp.ymin, mp.ymax]
    grid = cv2.imdecode(np.frombuffer(base64.b64decode(ws["grid"]), np.uint8), cv2.IMREAD_COLOR)
    W, H = 760, 620
    img = cv2.resize(grid, (W, H), interpolation=cv2.INTER_NEAREST)

    def c(px, py):
        return (int((px - ext[0]) / (ext[1] - ext[0]) * W), int((ext[3] - py) / (ext[3] - ext[2]) * H))

    for z in ws["zones"]:
        cv2.rectangle(img, c(z[0], z[3]), c(z[1], z[2]), (80, 80, 255), 2)
    for (tx, ty) in ws["trail"]:
        cv2.circle(img, c(tx, ty), 2, (120, 220, 120), -1)
    for a, b in zip(ws["path"][:-1], ws["path"][1:]):
        cv2.line(img, c(*a), c(*b), (255, 180, 60), 2)
    cv2.circle(img, c(0, 0), 9, (60, 220, 80), 2)
    cv2.putText(img, "HOME", (c(0, 0)[0] + 8, c(0, 0)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 220, 80), 1)
    for i, w in enumerate(ws["waypoints"]):
        cc = c(w["x"], w["y"])
        cv2.circle(img, cc, 11, (60, 220, 120) if w["done"] else (120, 120, 120), -1)
        cv2.putText(img, str(i + 1), (cc[0] - 4, cc[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 1)
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode() if ok else None


def _trail_distance(si):
    tr = si.mapper.trail
    return float(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(tr[:-1], tr[1:]))) if len(tr) > 1 else 0.0


def build_report(mission, si, how):
    rep_dir = abspath(CFG["report"]["dir"])
    snap_dir = abspath(CFG["report"]["snapshot_dir"])
    os.makedirs(rep_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"report_{ts}.html"
    fpath = os.path.join(rep_dir, fname)

    wps = mission.waypoints
    dur = (si.d.time - mission.started_wall) if mission.started_wall is not None else si.d.time
    dist = _trail_distance(si)
    b0 = mission.batt_start if mission.batt_start is not None else 100.0
    b1 = si.batt.pct
    plot = _path_plot(mission, si)
    events = si.events.all()

    def esc(s):
        return html.escape(str(s))

    # waypoint table
    wrows = "".join(
        f"<tr><td>{i+1}</td><td>{'🔍 Inspect' if w['inspect'] else 'Nav'}</td>"
        f"<td>({w['x']:.2f}, {w['y']:.2f})</td>"
        f"<td>{'✅' if w['done'] else '—'}</td>"
        f"<td>{('t='+str(w['reached_t'])+'s') if w['reached_t'] is not None else '—'}</td></tr>"
        for i, w in enumerate(wps))

    # inspection cards
    icards = ""
    for r in mission.inspections:
        img64 = _b64(os.path.join(snap_dir, r["snapshot"])) if r.get("snapshot") else None
        imgtag = f'<img src="data:image/png;base64,{img64}"/>' if img64 else "<div class='noimg'>no image</div>"
        icards += (f"<div class='card'>{imgtag}"
                   f"<div class='cap'><b>Marker {esc(r['marker'])}</b><br>"
                   f"t={r['t']}s @ ({r['x']}, {r['y']})</div></div>")
    if not icards:
        icards = "<p class='muted'>No inspection waypoints in this mission.</p>"

    # event rows
    erows = "".join(
        f"<tr class='{esc(e['type'])}'><td>{esc(e['wall'])}</td><td>{esc(e['t'])}s</td>"
        f"<td>{esc(e['type'])}</td><td>{esc(e['message'])}</td></tr>"
        for e in events)

    done = sum(1 for w in wps if w["done"])
    doc = f"""<!doctype html><html><head><meta charset="utf-8"/>
<title>Quad-Bot Mission Report {ts}</title><style>
body{{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;background:#0d1117;color:#c9d4e3;margin:0;padding:24px}}
h1{{margin:0 0 4px}} h2{{color:#8fa1b8;border-bottom:1px solid #2b3446;padding-bottom:4px;margin-top:28px}}
.muted{{color:#6b7787}} .grid{{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:12px 0}}
.kpi{{background:#161b22;border:1px solid #2b3446;border-radius:8px;padding:12px}}
.kpi b{{font-size:22px;display:block}} .kpi span{{color:#6b7787;font-size:12px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}} td,th{{border:1px solid #2b3446;padding:5px 8px;text-align:left;font-size:13px}}
th{{background:#161b22;color:#8fa1b8}} img{{max-width:260px;border-radius:6px;display:block}}
.card{{display:inline-block;background:#161b22;border:1px solid #2b3446;border-radius:8px;padding:8px;margin:6px}}
.cap{{font-size:12px;margin-top:6px}} .noimg{{width:260px;height:180px;background:#222;display:flex;align-items:center;justify-content:center;color:#666}}
.plot{{max-width:760px;border:1px solid #2b3446;border-radius:8px}}
tr.fall td,tr.estop td,tr.fault td{{color:#ff6b6b}} tr.inspect td,tr.waypoint td{{color:#79c0ff}}
tr.mission td,tr.report td{{color:#ffb020}} .badge{{padding:2px 10px;border-radius:12px;font-weight:700}}
.ok{{background:#12331c;color:#39d353}} .bad{{background:#331313;color:#ff6b6b}}
</style></head><body>
<h1>🐕‍🦺 Quad-Bot Mission Report</h1>
<div class="muted">{time.strftime('%Y-%m-%d %H:%M:%S')} &middot; outcome:
  <span class="badge {'ok' if how=='COMPLETE' else 'bad'}">{esc(how)}</span></div>

<div class="kpis">
  <div class="kpi"><b>{done}/{len(wps)}</b><span>waypoints reached</span></div>
  <div class="kpi"><b>{len(mission.inspections)}</b><span>inspections</span></div>
  <div class="kpi"><b>{dur:.0f}s</b><span>duration</span></div>
  <div class="kpi"><b>{dist:.1f} m</b><span>distance travelled</span></div>
  <div class="kpi"><b>{b0-b1:.0f}%</b><span>battery used ({b0:.0f}→{b1:.0f}%)</span></div>
</div>

<h2>Path</h2>
{'<img class="plot" src="data:image/png;base64,'+plot+'"/>' if plot else '<p class=muted>no map</p>'}

<h2>Waypoints</h2>
<table><tr><th>#</th><th>Type</th><th>Location</th><th>Reached</th><th>Time</th></tr>{wrows}</table>

<h2>Inspections</h2>
{icards}

<h2>Event Log ({len(events)})</h2>
<table><tr><th>Wall</th><th>Sim</th><th>Type</th><th>Message</th></tr>{erows}</table>

<p class="muted">Generated by app/reporting.py</p>
</body></html>"""
    with open(fpath, "w") as f:
        f.write(doc)
    return f"/reports/{fname}"
