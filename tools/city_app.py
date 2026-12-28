"""Traffic-control app of the final project (branch The-finel-project): a web page on the laptop with
the car's live video (with the lines), the city's buttons and what the car gets from the laptop.

It runs inside the drive program (tools/pink30/drive.py --city), in a background thread:
    CityApp(city).start(port)  ->  http://localhost:<port>
The drive loop calls publish(overlay_bgr, info) on every frame. Only FastAPI / uvicorn, which are already
in requirements.txt (the phone web app uses them).
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from mobilcar.city import CityState

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>City Traffic Control</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{--bg:#0f1218;--card:#181d26;--line:#262d3a;--text:#e6e9ef;--mute:#8b94a7;--accent:#5b8cff;
       --red:#ef4444;--amber:#f59e0b;--green:#22c55e}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 "Segoe UI",system-ui,Arial,sans-serif}
 header{display:flex;align-items:center;gap:14px;padding:14px 22px;border-bottom:1px solid var(--line)}
 header h1{font-size:18px;margin:0;font-weight:600;letter-spacing:.3px}
 .badge{padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#23304d;color:#9db8ff;text-transform:uppercase;letter-spacing:.6px}
 .dot{width:9px;height:9px;border-radius:50%;background:var(--green);display:inline-block;margin-right:6px}
 .conn{margin-left:auto;color:var(--mute);font-size:13px}
 main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,0.85fr) minmax(300px,0.8fr);gap:16px;padding:16px 20px}
 @media (max-width:1300px){main{grid-template-columns:minmax(0,1fr) minmax(0,0.8fr)} main .col{grid-column:1/-1}}
 #mapCard{padding:10px;display:flex;flex-direction:column;align-items:center;gap:8px}
 #mapCard img{max-width:100%;max-height:74vh;border-radius:8px;display:block;cursor:crosshair}
 .cardTitle{align-self:flex-start;font-size:12px;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:1px}
 .mapBar{display:flex;gap:8px;align-self:stretch} .mapBar button{flex:1;min-width:0;padding:8px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
 .card h2{margin:0 0 12px;font-size:12px;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:1px}
 #videoCard{padding:10px;display:flex;flex-direction:column;align-items:center;justify-content:flex-start;gap:8px;min-height:300px}
 #videoCard img{max-width:100%;max-height:74vh;border-radius:8px;display:block}
 .col{display:flex;flex-direction:column;gap:18px}
 .row{display:flex;gap:10px;flex-wrap:wrap}
 button{flex:1;min-width:92px;padding:11px 10px;border-radius:9px;border:1px solid var(--line);background:#222937;color:var(--text);
        font:600 13px "Segoe UI",system-ui,sans-serif;cursor:pointer;transition:.12s}
 button:hover{border-color:#3a4458;background:#283041} button.on{outline:2px solid var(--accent);background:#23304d}
 button.r{border-color:#5b2323}.r.on,.r:hover{background:#3a1717} button.y{border-color:#5b4515}.y.on,.y:hover{background:#3a2c10}
 button.g{border-color:#1d4d2e}.g.on,.g:hover{background:#13321f} button.danger{background:#3a1717;border-color:#7f1d1d}
 kbd{font:11px monospace;color:var(--mute);margin-left:4px}
 .light{display:flex;gap:14px;align-items:center;margin-bottom:14px}
 .lamp{width:34px;height:34px;border-radius:50%;background:#2a303c;box-shadow:inset 0 0 6px #0008}
 .lamp.red.lit{background:var(--red);box-shadow:0 0 18px var(--red)} .lamp.yellow.lit{background:var(--amber);box-shadow:0 0 18px var(--amber)}
 .lamp.green.lit{background:var(--green);box-shadow:0 0 18px var(--green)}
 .lightTxt{font-size:15px;font-weight:600;margin-left:6px} .mute{color:var(--mute)}
 .tele{display:grid;grid-template-columns:90px 1fr 64px;gap:10px 12px;align-items:center}
 .bar{height:10px;background:#232a37;border-radius:6px;position:relative;overflow:hidden}
 .fill{position:absolute;top:0;bottom:0;background:var(--accent);border-radius:6px;transition:.15s}
 .mid{position:absolute;left:50%;top:-3px;bottom:-3px;width:2px;background:#4a5366}
 .val{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
 .state{display:flex;gap:10px;align-items:center;margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
 .chip{padding:4px 10px;border-radius:999px;font-weight:700;font-size:12px;letter-spacing:.5px}
 .chip.DRIVING,.chip.TRACKING{background:#13321f;color:#6ee7a0} .chip.STOPPED,.chip.WAITING,.chip.LOST{background:#3a1717;color:#fca5a5}
 .chip.HOLD,.chip.BACKING{background:#3a2c10;color:#fcd34d}
 #reason{font-size:14px} ul{list-style:none;margin:0;padding:0;max-height:230px;overflow:auto}
 li{display:flex;gap:10px;padding:6px 0;border-bottom:1px solid #1f2530;font-size:13px} li span{color:var(--mute);min-width:48px;font-variant-numeric:tabular-nums}
 .hint{color:var(--mute);font-size:12px;margin-top:10px}
</style></head><body>
<header><h1>City Traffic Control</h1><span class="badge" id="source">-</span>
 <span class="conn" id="conn"><span class="dot"></span>connected</span></header>
<main>
 <div class="card" id="videoCard"><div class="cardTitle">The car's camera</div><img src="/video" alt="live view"></div>
 <div class="card" id="mapCard"><div class="cardTitle">The city from above</div>
  <img id="mapImg" src="/map" alt="city map" onclick="place(event)">
  <div class="mapBar"><button onclick="flip()">Direction &#8634;</button></div>
  <div class="hint" style="margin:0">Click on the map where the car really is: its position is an estimate.</div></div>
 <div class="col">
  <div class="card"><h2>Traffic light</h2>
   <div class="light"><div class="lamp red" id="l_red"></div><div class="lamp yellow" id="l_yellow"></div>
    <div class="lamp green" id="l_green"></div><div class="lightTxt" id="lightTxt">-</div></div>
   <div class="row">
    <button class="r" id="b_red" onclick="cmd('red')">Red<kbd>R</kbd></button>
    <button class="y" id="b_yellow" onclick="cmd('yellow')">Yellow<kbd>Y</kbd></button>
    <button class="g" id="b_green" onclick="cmd('green')">Green<kbd>G</kbd></button>
    <button id="b_timer" onclick="cmd('timer')">Auto cycle<kbd>A</kbd></button>
   </div></div>
  <div class="card"><h2>City events</h2>
   <div class="row">
    <button id="b_ped" onclick="cmd('pedestrian')">Pedestrian<kbd>P</kbd></button>
    <button id="b_slow" onclick="cmd('slow')">Slow zone<kbd>S</kbd></button>
    <button id="b_obs" onclick="cmd('obstacle')">Obstacle<kbd>O</kbd></button>
   </div><div class="row" style="margin-top:10px">
    <button class="danger" id="b_em" onclick="cmd('emergency')">Emergency stop<kbd>Space</kbd></button>
    <button id="b_reset" onclick="cmd('reset')">Reset<kbd>X</kbd></button>
   </div>
   <div class="hint" id="obsHint">Obstacle: simulator only. The real car finds real objects with its camera (a red box).</div></div>
  <div class="card"><h2>What the car receives</h2>
   <div class="tele">
    <div class="mute">Steering</div><div class="bar"><div class="mid"></div><div class="fill" id="wFill"></div></div><div class="val" id="wVal">-</div>
    <div class="mute">Speed</div><div class="bar"><div class="fill" id="sFill" style="left:0"></div></div><div class="val" id="sVal">-</div>
   </div>
   <div class="state"><span class="chip" id="chip">-</span><span id="reason" class="mute">-</span></div></div>
  <div class="card"><h2>Event log</h2><ul id="log"></ul></div>
 </div>
</main>
<script>
const $ = id => document.getElementById(id);
async function cmd(c){ try{ await fetch('/city/'+c,{method:'POST'}); }catch(e){} poll(); }
async function place(e){ const r=e.target.getBoundingClientRect();
  try{ await fetch('/place?x='+((e.clientX-r.left)/r.width)+'&y='+((e.clientY-r.top)/r.height),{method:'POST'}); }catch(err){} }
async function flip(){ try{ await fetch('/flip',{method:'POST'}); }catch(e){} }
document.addEventListener('keydown', e => {
  const k = {r:'red',y:'yellow',g:'green',a:'timer',p:'pedestrian',s:'slow',o:'obstacle',x:'reset',' ':'emergency'}[e.key.toLowerCase()];
  if(k){ e.preventDefault(); cmd(k); } });
function cap(s){ return s ? s.charAt(0).toUpperCase()+s.slice(1) : s; }
async function poll(){
 try{
  const s = await (await fetch('/status')).json();
  $('conn').innerHTML = '<span class="dot"></span>connected';
  $('source').textContent = s.source;
  $('videoCard').style.display = s.has_video ? 'flex' : 'none';
  $('mapCard').style.display = s.has_map ? 'flex' : 'none';
  $('obsHint').style.display = s.source === 'simulator' ? 'none' : 'block';
  for(const c of ['red','yellow','green']){ $('l_'+c).classList.toggle('lit', s.light===c); $('b_'+c).classList.toggle('on', s.light===c && !s.timer); }
  $('lightTxt').innerHTML = cap(s.light) + (s.timer ? ' <span class="mute">auto</span>' : '');
  $('b_timer').classList.toggle('on', s.timer); $('b_slow').classList.toggle('on', s.slow_zone);
  $('b_em').classList.toggle('on', s.emergency); $('b_obs').classList.toggle('on', s.obstacle);
  $('b_ped').classList.toggle('on', s.pedestrian_s>0);
  $('b_ped').firstChild.textContent = s.pedestrian_s>0 ? 'Crossing '+s.pedestrian_s.toFixed(1)+'s' : 'Pedestrian';
  const c = s.car, w = c.wheel;
  const dir = w<45 ? 'L' : (w>55 ? 'R' : '');
  $('wFill').style.left = Math.min(50,w)+'%'; $('wFill').style.width = Math.abs(w-50)+'%';
  $('wVal').textContent = Math.round(w)+'% '+dir;
  $('sFill').style.width = Math.min(100, Math.abs(c.speed)/25*100)+'%';
  $('sFill').style.background = c.speed<0 ? 'var(--amber)' : 'var(--accent)';
  $('sVal').textContent = c.speed.toFixed(1)+'%';
  let st = c.state || (c.speed>0 ? 'DRIVING' : 'STOPPED');
  if(st==='TRACKING') st = c.speed>0 ? 'DRIVING' : 'STOPPED';
  $('chip').textContent = st; $('chip').className = 'chip '+st.split(' ')[0];
  $('reason').textContent = c.reason ? cap(c.reason) : (c.state==='HOLD' ? 'Line not seen: holding the last decision' : (c.state==='LOST' ? 'Line lost' : 'Following the lane'));
  $('log').innerHTML = s.events.map(e => '<li><span>'+e[0].toFixed(1)+'s</span>'+e[1]+'</li>').join('');
 }catch(e){ $('conn').innerHTML = '<span class="dot" style="background:var(--red)"></span>not connected'; }
}
setInterval(poll, 200); poll();
</script></body></html>
"""


class CityApp:
    def __init__(self, city: CityState):
        self.city = city
        self._jpeg: bytes | None = None
        self._lock = threading.Lock()
        self._seq = 0
        self._map_jpeg: bytes | None = None
        self._map_seq = 0
        self.view = None                     # tools.city_view.CityView: the map from above (real car / replay)
        self.app = self._make_app()
        self._server = None

    def publish(self, overlay_bgr: np.ndarray) -> None:
        """The drive loop's latest picture (with the lines). Encoded once here, served to every viewer."""
        ok, buf = cv2.imencode(".jpg", overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()
                self._seq += 1

    def publish_map(self, map_bgr: np.ndarray) -> None:
        """The map from above (the simulator draws its own; with the car the app's thread draws it)."""
        ok, buf = cv2.imencode(".jpg", map_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._lock:
                self._map_jpeg = buf.tobytes()
                self._map_seq += 1

    def show_map(self, view, fps: float = 8.0) -> None:
        """Draw `view` (CityView) FPS times a second in a thread of its own, so the drive loop does not wait."""
        self.view = view

        def loop():
            while True:
                try:
                    self.publish_map(view.render(time.monotonic()))
                except Exception as e:                       # the map must never stop the car
                    print("city map:", e)
                time.sleep(1.0 / fps)
        threading.Thread(target=loop, daemon=True, name="city-map").start()

    def _stream(self, which: str):
        seen = -1
        while True:
            with self._lock:
                jpg, seq = (self._jpeg, self._seq) if which == "video" else (self._map_jpeg, self._map_seq)
            if jpg is not None and seq != seen:
                seen = seq
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.03)

    def _make_app(self) -> FastAPI:
        app = FastAPI(title="City traffic control")

        @app.get("/", response_class=HTMLResponse)
        def index():
            return PAGE

        @app.get("/status")
        def status():
            s = self.city.status()
            s["has_video"] = self._jpeg is not None
            s["has_map"] = self._map_jpeg is not None
            return s

        @app.get("/map")
        def map_stream():
            return StreamingResponse(self._stream("map"), media_type="multipart/x-mixed-replace; boundary=f")

        @app.post("/place")
        def place(x: float, y: float):
            if self.view is not None:
                self.view.click(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))
                self.city.log("Car placed on the map")
            return {"ok": self.view is not None}

        @app.post("/flip")
        def flip():
            if self.view is not None:
                self.view.loc.flip()
                self.city.log("Map: the car's direction switched")
            return {"ok": self.view is not None}

        @app.post("/city/{cmd}")
        def command(cmd: str):
            try:
                return self.city.command(cmd)
            except ValueError as e:
                raise HTTPException(400, str(e))

        @app.get("/video")
        def video():
            return StreamingResponse(self._stream("video"), media_type="multipart/x-mixed-replace; boundary=f")

        return app

    def start(self, port: int = 8010) -> None:
        """Serve the page in a background thread (the drive loop keeps the main thread)."""
        import uvicorn
        config = uvicorn.Config(self.app, host="0.0.0.0", port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        threading.Thread(target=self._server.run, daemon=True, name="city-app").start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
