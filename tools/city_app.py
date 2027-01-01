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
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response, StreamingResponse

from mobilcar.city import CityState

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>City Traffic Control</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{
  --bg:#030816;--panel:rgba(9,20,44,.62);--panel2:rgba(16,34,70,.55);--line:rgba(96,165,250,.18);--line2:rgba(96,165,250,.30);
  --text:#e6f1ff;--mute:#8fb0d8;--faint:#5f7fa8;--accent:#38bdf8;--accent2:rgba(56,189,248,.16);--glow:0 0 18px rgba(56,189,248,.35);
  --red:#ef4444;--amber:#f5a524;--green:#22c55e;--r:16px;--gap:16px}
 *{box-sizing:border-box}
 html,body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 "Segoe UI",system-ui,-apple-system,Arial,sans-serif}
 /* header */
 header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:14px;padding:12px 22px;
  background:rgba(13,17,23,.92);backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
 .brand{display:flex;align-items:center;gap:10px}
 .logo{width:28px;height:28px;border-radius:8px;background:linear-gradient(135deg,#6b8afd,#9b6bfd);display:grid;place-items:center}
 .logo i{width:10px;height:16px;border-radius:3px;background:#0d1117;display:block}
 h1{font-size:16px;margin:0;font-weight:650;letter-spacing:.2px}
 .sub{color:var(--mute);font-size:12px}
 .pill{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;font-size:12px;font-weight:600;
  border:1px solid var(--line2);background:var(--panel2);color:var(--mute)}
 .hstat{display:flex;gap:8px;margin-left:auto;align-items:center}
 .dot{width:8px;height:8px;border-radius:50%;background:var(--green)}
 .chip{white-space:nowrap;padding:4px 11px;border-radius:999px;font-weight:700;font-size:12px;letter-spacing:.6px;border:1px solid transparent}
 .chip.go{background:rgba(34,197,94,.12);color:#86efac;border-color:rgba(34,197,94,.35)}
 .chip.stop{background:rgba(239,68,68,.12);color:#fca5a5;border-color:rgba(239,68,68,.35)}
 .chip.wait{background:rgba(245,165,36,.12);color:#fcd34d;border-color:rgba(245,165,36,.35)}
 .chip.idle{background:var(--panel2);color:var(--mute);border-color:var(--line2)}
 /* layout */
 main{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,.85fr) 330px;gap:var(--gap);padding:var(--gap) 22px 22px;align-items:start}
 @media (max-width:1320px){main{grid-template-columns:minmax(0,1fr) minmax(0,.8fr)} .side{grid-column:1/-1;display:grid!important;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}}
 .panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);overflow:hidden}
 .ph{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:11px 14px;border-bottom:1px solid var(--line)}
 .ph h2{margin:0;font-size:12px;font-weight:650;color:var(--mute);text-transform:uppercase;letter-spacing:1.1px}
 .pb{padding:14px}
 .media{padding:10px;display:flex;justify-content:center;background:#0b0f14}
 .media img{display:block;max-width:100%;max-height:72vh;border-radius:10px}
 #videoCard .media img{width:100%;height:auto;object-fit:contain}
 #mapImg{cursor:crosshair}
 .side{display:flex;flex-direction:column;gap:var(--gap)}
 .hint{color:var(--faint);font-size:12px;margin-top:10px}
 /* buttons */
 .row{display:grid;grid-template-columns:repeat(auto-fit,minmax(86px,1fr));gap:8px}
 button{appearance:none;display:flex;align-items:center;justify-content:center;gap:7px;padding:10px 10px;border-radius:10px;
  border:1px solid var(--line2);background:var(--panel2);color:var(--text);font:600 13px "Segoe UI",system-ui,sans-serif;
  cursor:pointer;transition:background .12s,border-color .12s,transform .06s,box-shadow .12s}
 button:hover{background:#222b37;border-color:#46526a}
 button:active{transform:translateY(1px)}
 button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
 button.on{background:var(--accent2);border-color:var(--accent);box-shadow:0 0 0 1px var(--accent) inset}
 button .sw{width:9px;height:9px;border-radius:50%}
 button.danger{background:rgba(239,68,68,.12);border-color:rgba(239,68,68,.45);color:#fecaca}
 button.danger:hover{background:rgba(239,68,68,.2)} button.danger.on{background:var(--red);color:#fff;border-color:var(--red);box-shadow:none}
 kbd{font:600 10px ui-monospace,Consolas,monospace;color:var(--faint);border:1px solid var(--line2);border-radius:4px;padding:0 4px}
 .ghost{background:transparent;padding:6px 10px;font-size:12px}
 /* traffic light */
 .tl{display:flex;align-items:center;gap:16px;margin-bottom:14px}
 .housing{display:flex;flex-direction:column;gap:7px;padding:9px 8px;border-radius:14px;background:#0a0d12;border:1px solid var(--line2);box-shadow:inset 0 2px 6px #0009}
 .lamp{width:26px;height:26px;border-radius:50%;background:#232a35;box-shadow:inset 0 -3px 5px #0008}
 .lamp.red.lit{background:radial-gradient(circle at 40% 35%,#ffb4b4,var(--red) 55%);box-shadow:0 0 16px rgba(239,68,68,.75)}
 .lamp.yellow.lit{background:radial-gradient(circle at 40% 35%,#ffe7b0,var(--amber) 55%);box-shadow:0 0 16px rgba(245,165,36,.75)}
 .lamp.green.lit{background:radial-gradient(circle at 40% 35%,#c8f7d8,var(--green) 55%);box-shadow:0 0 16px rgba(34,197,94,.75)}
 .tlTxt{display:flex;flex-direction:column;gap:2px} .big{font-size:20px;font-weight:700} .mute{color:var(--mute)}
 /* telemetry */
 .tele{display:grid;grid-template-columns:70px 1fr 70px;gap:12px;align-items:center}
 .bar{height:8px;background:#232a36;border-radius:6px;position:relative;overflow:hidden}
 .fill{position:absolute;top:0;bottom:0;background:var(--accent);border-radius:6px;transition:.15s}
 .mid{position:absolute;left:50%;top:-2px;bottom:-2px;width:2px;background:#4a5568}
 .val{text-align:right;font-variant-numeric:tabular-nums;font-weight:650}
 .state{display:flex;gap:10px;align-items:center;margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
 #reason{font-size:13px;color:var(--mute)}
 /* log */
 ul{list-style:none;margin:0;padding:0;max-height:220px;overflow:auto}
 li{display:flex;gap:12px;padding:7px 0;border-bottom:1px solid #1f2631;font-size:13px}
 li:last-child{border-bottom:0} li span{color:var(--faint);min-width:46px;font-variant-numeric:tabular-nums}
 /* ---- space / tech theme (28-12, May) ---- */
 html{background:radial-gradient(1200px 700px at 70% -10%,rgba(56,189,248,.16),transparent 60%),
  radial-gradient(900px 600px at -10% 110%,rgba(129,140,248,.18),transparent 60%),var(--bg);min-height:100%}
 body{background:transparent}
 #bg{position:fixed;inset:0;width:100%;height:100%;z-index:-1;pointer-events:none}
 header{background:rgba(3,8,22,.62);backdrop-filter:blur(14px) saturate(140%);border-bottom:1px solid var(--line2);
  box-shadow:0 1px 0 rgba(56,189,248,.25),0 8px 30px rgba(0,0,0,.35)}
 header::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:1px;
  background:linear-gradient(90deg,transparent,#38bdf8,#a78bfa,transparent);opacity:.8}
 .logo{width:38px;height:38px;border-radius:0;background:none;filter:drop-shadow(0 0 8px rgba(56,189,248,.7))}
 h1{font-size:18px;font-weight:700;letter-spacing:2.5px;text-transform:uppercase;
  background:linear-gradient(90deg,#e0f2ff,#7dd3fc 45%,#c4b5fd);-webkit-background-clip:text;background-clip:text;color:transparent}
 .sub{color:var(--mute);letter-spacing:.6px}
 .pill{background:rgba(16,34,70,.55);border-color:var(--line2);color:#bcd7f5;backdrop-filter:blur(6px)}
 .panel{position:relative;background:linear-gradient(160deg,rgba(14,30,64,.70),rgba(6,14,32,.62));border:1px solid var(--line);
  backdrop-filter:blur(12px) saturate(130%);box-shadow:0 0 0 1px rgba(56,189,248,.05) inset,0 12px 40px rgba(0,0,0,.45),0 0 30px rgba(56,189,248,.06);
  overflow:visible}
 .panel::before,.panel::after{content:"";position:absolute;width:18px;height:18px;border:2px solid #38bdf8;pointer-events:none;
  filter:drop-shadow(0 0 4px rgba(56,189,248,.9))}
 .panel::before{top:-1px;left:-1px;border-right:0;border-bottom:0;border-top-left-radius:var(--r)}
 .panel::after{bottom:-1px;right:-1px;border-left:0;border-top:0;border-bottom-right-radius:var(--r)}
 .ph{border-bottom:1px solid var(--line)}
 .ph h2{color:#7dd3fc;letter-spacing:2px;display:flex;align-items:center;gap:8px}
 .ph h2::before{content:"";width:7px;height:7px;border-radius:50%;background:#38bdf8;box-shadow:0 0 10px #38bdf8;animation:pulse 2s infinite}
 @keyframes pulse{50%{opacity:.35}}
 .media{position:relative;background:rgba(2,6,16,.75);border-radius:0 0 var(--r) var(--r)}
 .media img{border-radius:10px;box-shadow:0 0 0 1px rgba(56,189,248,.25),0 0 24px rgba(56,189,248,.15)}
 .media::after{content:"";position:absolute;inset:10px;border-radius:10px;pointer-events:none;
  background:repeating-linear-gradient(0deg,rgba(125,211,252,.05) 0 1px,transparent 1px 3px)}
 button{background:linear-gradient(180deg,rgba(22,44,88,.65),rgba(10,24,52,.65));border:1px solid var(--line2);color:#e6f1ff;
  backdrop-filter:blur(6px);letter-spacing:.3px}
 button:hover{background:linear-gradient(180deg,rgba(30,64,120,.75),rgba(14,34,72,.75));border-color:#38bdf8;box-shadow:var(--glow)}
 button.on{background:linear-gradient(180deg,rgba(56,189,248,.35),rgba(56,189,248,.12));border-color:#38bdf8;
  box-shadow:0 0 0 1px #38bdf8 inset,var(--glow)}
 button.danger{background:linear-gradient(180deg,rgba(239,68,68,.22),rgba(239,68,68,.08))}
 button.danger:hover{box-shadow:0 0 18px rgba(239,68,68,.45);border-color:#f87171}
 kbd{color:#7dd3fc;border-color:rgba(56,189,248,.4)}
 .housing{background:rgba(2,6,16,.85);border-color:var(--line2)}
 .bar{background:rgba(56,189,248,.10);box-shadow:0 0 0 1px rgba(56,189,248,.15) inset}
 .fill{background:linear-gradient(90deg,#38bdf8,#a78bfa);box-shadow:0 0 10px rgba(56,189,248,.7)}
 li{border-bottom:1px solid rgba(96,165,250,.12)} li span{color:#7dd3fc}
 .chip.go{box-shadow:0 0 14px rgba(34,197,94,.35)} .chip.stop{box-shadow:0 0 14px rgba(239,68,68,.35)}
 .chip.wait{box-shadow:0 0 14px rgba(245,165,36,.35)}
 main.novideo{grid-template-columns:minmax(0,1fr) 380px;max-width:1500px;margin:0 auto}
 main.novideo #mapImg{max-height:80vh}
 #mapCard{min-width:0;overflow:hidden}
 .dash{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;align-items:center;margin-top:12px;
  min-width:0}
 .gauge{text-align:center} .gauge svg{width:100%;max-width:230px;display:block;margin:0 auto}
 .gl{color:var(--faint);font-size:11px;letter-spacing:.4px;text-transform:uppercase;margin-top:2px}
 .read{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 10px;font-size:13px;font-variant-numeric:tabular-nums;
  min-width:0;grid-column:1/-1}
 .read span{color:var(--faint);white-space:nowrap} .read b{text-align:right;font-weight:600;color:#e6f1ff;overflow-wrap:anywhere}
 .read b.na{color:#64748b;font-weight:400} .read em{font-style:normal;font-size:10px;color:#7dd3fc;margin-left:4px}
 .cbar{height:6px;border-radius:4px;background:rgba(56,189,248,.12);overflow:hidden;margin-top:3px}
 .cbar i{display:block;height:100%;background:linear-gradient(90deg,#38bdf8,#a78bfa);width:0}
 @media (max-width:700px){.dash{grid-template-columns:1fr 1fr}}
 .laps{grid-column:1/-1;margin-top:4px;overflow-x:auto;min-width:0} .laps h3{font-size:12px;color:var(--faint);letter-spacing:.4px;
  text-transform:uppercase;margin:6px 0 4px;font-weight:600} .laps h3 b{color:#7dd3fc;font-size:15px;margin-left:6px}
 .lapT{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
 .lapT th,.lapT td{padding:4px 4px;white-space:nowrap;text-align:right;border-bottom:1px solid rgba(96,165,250,.12)}
 .lapT th{color:var(--faint);font-weight:600;white-space:normal;vertical-align:bottom} .lapT td:first-child,.lapT th:first-child{text-align:left}
 .lapT td.bad{color:#f5a524}
 ::-webkit-scrollbar{width:8px} ::-webkit-scrollbar-thumb{background:rgba(56,189,248,.3);border-radius:8px}
</style></head><body>
<canvas id="bg"></canvas>
<header>
 <div class="brand"><div class="logo"><svg viewBox="0 0 40 40" width="38" height="38"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#7dd3fc"/><stop offset="1" stop-color="#a78bfa"/></linearGradient></defs>
<polygon points="20,2 36,11 36,29 20,38 4,29 4,11" fill="rgba(56,189,248,.12)" stroke="url(#lg)" stroke-width="2"/>
<polygon points="20,9 30,14.5 30,25.5 20,31 10,25.5 10,14.5" fill="none" stroke="#38bdf8" stroke-width="1" opacity=".6"/>
<circle cx="20" cy="20" r="4" fill="#7dd3fc"/><path d="M20 9v7M30 14.5l-6 3.5M30 25.5l-6-3.5M20 31v-7M10 25.5l6-3.5M10 14.5l6 3.5" stroke="#7dd3fc" stroke-width="1"/>
</svg></div>
  <div><h1>City Traffic Control</h1><div class="sub">mobilcar final project</div></div></div>
 <span class="pill" id="source">-</span>
 <div class="hstat">
  <span class="chip idle" id="hChip">-</span>
  <span class="pill" id="hLight"><span class="dot" id="hLightDot"></span><span id="hLightTxt">-</span></span>
  <span class="pill" id="hSpeed">0.0 %</span>
  <span class="pill" id="conn"><span class="dot"></span>connected</span>
 </div>
</header>
<main>
 <section class="panel" id="videoCard">
  <div class="ph"><h2>Driver's view &middot; the car's camera</h2><span class="sub">light, pedestrian and objects drawn in</span></div>
  <div class="media"><img id="videoImg" alt="live view"></div></section>
 <section class="panel" id="mapCard">
  <div class="ph"><h2 id="mapTitle">The city from above</h2><button class="ghost" id="b_flip" onclick="flip()">Direction &#8634;</button></div>
  <div class="pb odo" id="odoBar" style="display:none;padding-bottom:0"><div class="row">
   <button id="m_city" onclick="odoMode('city')">City</button><button id="m_odometry" onclick="odoMode('odometry')">Live Odometry</button>
   <button class="danger" id="b_odoReset" onclick="odoReset()">Reset map &#8634;</button>
   <button id="b_home" onclick="home('return')">Return Home</button><button id="b_setHome" onclick="home('set')">Set Home</button>
   <button id="b_homeX" onclick="home('cancel')" style="display:none">Cancel return</button></div></div>
  <div class="media"><img id="mapImg" alt="city map" onclick="place(event)"></div>
  <div class="pb" style="padding-top:0"><div class="hint" id="mapHint">Finding where the car is: it learns from the car's turns (drive a little).</div>
   <div class="dash" id="odoDash" style="display:none">
    <div class="gauge"><svg viewBox="0 0 200 150" id="spd">
     <path id="spdArc" fill="none" stroke="rgba(56,189,248,.18)" stroke-width="10" stroke-linecap="round"/>
     <path id="spdVal" fill="none" stroke="#38bdf8" stroke-width="10" stroke-linecap="round"/>
     <g id="spdTicks"></g>
     <line id="spdNeedle" x1="100" y1="100" x2="100" y2="34" stroke="#e6f1ff" stroke-width="3" stroke-linecap="round"/>
     <circle cx="100" cy="100" r="6" fill="#e6f1ff"/>
     <text id="spdNum" x="100" y="128" text-anchor="middle" font-size="22" font-weight="700" fill="#e6f1ff">--</text>
     <text x="100" y="143" text-anchor="middle" font-size="10" fill="#7dd3fc">cm/s</text>
     <text id="spdGear" x="160" y="132" text-anchor="middle" font-size="18" font-weight="700" fill="#64748b">-</text>
    </svg><div class="gl">Speed &middot; measured by the camera</div></div>
    <div class="gauge"><svg viewBox="0 0 140 140" id="hdg">
     <circle cx="70" cy="70" r="58" fill="rgba(2,6,16,.6)" stroke="rgba(56,189,248,.35)" stroke-width="2"/>
     <g id="hdgTicks"></g>
     <text x="70" y="24" text-anchor="middle" font-size="9" fill="#7dd3fc">START</text>
     <g id="hdgArrow"><path d="M70 22 L80 52 L70 46 L60 52 Z" fill="#64c6ff"/><line x1="70" y1="46" x2="70" y2="96" stroke="#64c6ff" stroke-width="3"/></g>
     <text id="hdgNum" x="70" y="88" text-anchor="middle" font-size="18" font-weight="700" fill="#e6f1ff">0&#176;</text>
    </svg><div class="gl">Heading &middot; from the start</div></div>
    <div class="read">
     <span>Heading</span><b id="r_head">-</b>
     <span>Angular velocity</span><b id="r_rate">-</b>
     <span>Frame rotation</span><b id="r_dth">-</b>
     <span>Accumulated rotation</span><b id="r_yaw">-</b>
     <span>Lap rotation</span><b id="r_laprot">-</b>
     <span>Lap error</span><b id="r_laperr">-</b>
     <span>Steering angle</span><b id="r_steer">-</b>
     <span>Turn radius</span><b id="r_radius">-</b>
     <span>Distance</span><b id="r_dist">-</b>
     <span>Position</span><b id="r_pos">-</b>
     <span>Map</span><b id="r_phase">-</b>
     <span>Raw drift</span><b id="r_gap">-</b>
     <span>Stopped for</span><b id="r_stop">-</b>
     <span>Map driver</span><b id="r_shadow">-</b>
     <span>Confidence</span><b id="r_conf">-</b>
     <span></span><div class="cbar"><i id="r_cbar"></i></div>
     <span>Home</span><b id="h_state">-</b>
     <span>Home distance</span><b id="h_dist">-</b>
     <span>Verified returns home</span><b id="h_passes">-</b>
     <span>Home confidence</span><b id="h_conf">-</b>
     <span>Return Home</span><b id="h_rth">-</b>
    </div>
    <div class="laps"><h3>Laps on the learned map<b id="lapN">0</b></h3>
     <table class="lapT"><thead><tr><th>Lap</th><th>Time s</th><th>Length cm</th><th>Raw turn</th><th>True</th>
      <th>Error</th><th>Error %</th><th>Closure cm</th></tr></thead><tbody id="lapRows"><tr><td colspan="8"
      style="text-align:left;color:#64748b">a lap ends when the camera sees the start view again</td></tr></tbody></table>
     <div class="hint">True = 360&#176; x laps + the rotation between the start view and the return view, measured
      in the image (SIFT + RANSAC). The raw turn is never corrected by the map.</div></div></div></div></section>
 <aside class="side">
  <section class="panel"><div class="ph"><h2>Traffic light</h2><span class="sub" id="lightMode">manual</span></div><div class="pb">
   <div class="tl"><div class="housing"><div class="lamp red" id="l_red"></div><div class="lamp yellow" id="l_yellow"></div>
    <div class="lamp green" id="l_green"></div></div>
    <div class="tlTxt"><span class="big" id="lightTxt">-</span><span class="mute" id="lightSub">-</span></div></div>
   <div class="row">
    <button id="b_red" onclick="cmd('red')"><span class="sw" style="background:var(--red)"></span>Red<kbd>R</kbd></button>
    <button id="b_yellow" onclick="cmd('yellow')"><span class="sw" style="background:var(--amber)"></span>Yellow<kbd>Y</kbd></button>
    <button id="b_green" onclick="cmd('green')"><span class="sw" style="background:var(--green)"></span>Green<kbd>G</kbd></button>
   </div>
   <div class="row" style="margin-top:8px"><button id="b_timer" onclick="cmd('timer')">Automatic cycle<kbd>A</kbd></button></div>
  </div></section>
  <section class="panel"><div class="ph"><h2>City events</h2></div><div class="pb">
   <div class="row">
    <button id="b_ped" onclick="cmd('pedestrian')">Pedestrian<kbd>P</kbd></button>
    <button id="b_slow" onclick="cmd('slow')">Slow zone<kbd>S</kbd></button>
    <button id="b_obs" onclick="cmd('obstacle')">Obstacle<kbd>O</kbd></button>
   </div>
   <div class="row" style="margin-top:8px">
    <button id="b_onc" onclick="cmd('oncoming')">Oncoming car<kbd>C</kbd></button>
    <button id="b_crowd" onclick="cmd('crowd')">Crowd + bike<kbd>W</kbd></button>
    <button id="b_bike" onclick="cmd('bike')">Cyclist<kbd>B</kbd></button>
   </div>
   <div class="row" style="margin-top:8px"><button id="b_live" style="grid-column:1/-1" onclick="cmd('live')">Live city (things happen by themselves)<kbd>L</kbd></button></div>
   <div class="row" style="margin-top:8px">
    <button class="danger" id="b_em" onclick="cmd('emergency')">Emergency stop<kbd>Space</kbd></button>
    <button id="b_reset" onclick="cmd('reset')">Reset<kbd>X</kbd></button>
    <button class="danger" id="b_fin" style="grid-column:1/-1;display:none" onclick="finish()">Finish drive (stop and save)</button>
   </div>
   <div class="hint" id="obsHint">Obstacle: simulator only. The real car finds real objects with its camera (a red box).</div>
  </div></section>
  <section class="panel"><div class="ph"><h2>What the car receives</h2></div><div class="pb">
   <div class="tele">
    <div class="mute">Steering</div><div class="bar"><div class="mid"></div><div class="fill" id="wFill"></div></div><div class="val" id="wVal">-</div>
    <div class="mute">Speed</div><div class="bar"><div class="fill" id="sFill" style="left:0"></div></div><div class="val" id="sVal">-</div>
   </div>
   <div class="state"><span class="chip idle" id="chip">-</span><span id="reason">-</span></div>
   <div class="read" id="drv" style="margin-top:12px">
    <span>Obstacle distance</span><b id="m_obs">-</b>
    <span>Driving state</span><b id="m_state">-</b>
    <span>Lane deviation</span><b id="m_dev">-</b>
    <span id="m_nobL" style="display:none">Not going round</span><b id="m_nob" style="display:none">-</b>
   </div>
  </div></section>
  <section class="panel"><div class="ph"><h2>Event log</h2></div><div class="pb" style="padding-top:6px;padding-bottom:6px"><ul id="log"></ul></div></section>
 </aside>
</main>
<script>
/* the space background: drifting points joined by light lines, stars and slow light waves (cheap: ~30 fps) */
(function(){
 const cv=document.getElementById('bg'), cx=cv.getContext('2d');
 const still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
 let W=0,H=0,P=[],S=[],t=0,last=0;
 function size(){ W=cv.width=innerWidth; H=cv.height=innerHeight;
  const n=Math.min(90,Math.round(W*H/22000));
  P=[...Array(n)].map(()=>({x:Math.random()*W,y:Math.random()*H,vx:(Math.random()-.5)*.25,vy:(Math.random()-.5)*.25,r:Math.random()*1.6+.6}));
  S=[...Array(160)].map(()=>({x:Math.random()*W,y:Math.random()*H,a:Math.random()*.6+.1,p:Math.random()*6})); }
 function frame(ms){
  if(!still) requestAnimationFrame(frame); if(ms-last<33) return; last=ms; t+=.016;
  cx.clearRect(0,0,W,H);
  for(const s of S){ cx.globalAlpha=s.a*(.6+.4*Math.sin(t*1.5+s.p)); cx.fillStyle='#cfe8ff'; cx.fillRect(s.x,s.y,1.2,1.2); }
  cx.globalAlpha=1;
  for(let k=0;k<3;k++){ cx.beginPath();                       // light waves across the screen
   for(let x=0;x<=W;x+=12){ const y=H*(.32+.18*k)+Math.sin(x*.004+t*(.6+.2*k)+k)*28+Math.sin(x*.011-t)*8;
    x?cx.lineTo(x,y):cx.moveTo(x,y); }
   cx.strokeStyle=k==1?'rgba(167,139,250,.10)':'rgba(56,189,248,.10)'; cx.lineWidth=1.4; cx.stroke(); }
  for(const p of P){ p.x+=p.vx; p.y+=p.vy; if(p.x<0||p.x>W) p.vx*=-1; if(p.y<0||p.y>H) p.vy*=-1; }
  for(let i=0;i<P.length;i++) for(let j=i+1;j<P.length;j++){
   const a=P[i],b=P[j],d=Math.hypot(a.x-b.x,a.y-b.y);
   if(d<140){ cx.strokeStyle='rgba(56,189,248,'+(.22*(1-d/140))+')'; cx.lineWidth=1; cx.beginPath(); cx.moveTo(a.x,a.y); cx.lineTo(b.x,b.y); cx.stroke(); } }
  for(const p of P){ cx.beginPath(); cx.arc(p.x,p.y,p.r,0,7); cx.fillStyle='rgba(125,211,252,.85)';
   cx.shadowColor='#38bdf8'; cx.shadowBlur=8; cx.fill(); cx.shadowBlur=0; }
 }
 addEventListener('resize',size); size();
 if(still){ last=-1e9; frame(0); } else requestAnimationFrame(frame);
})();
</script>
<script>
const $ = id => document.getElementById(id);
async function finish(){ if(!confirm('Finish the drive? The car stops and the run is saved.')) return;
  FIN.mine = true; finOpen(); try{ await fetch('/finish',{method:'POST'}); }catch(e){} finPoll(); }
async function cmd(c){ try{ await fetch('/city/'+c,{method:'POST'}); }catch(e){} poll(); }
async function place(e){ const r=e.target.getBoundingClientRect();
  try{ await fetch('/place?x='+((e.clientX-r.left)/r.width)+'&y='+((e.clientY-r.top)/r.height),{method:'POST'}); }catch(err){} }
async function flip(){ try{ await fetch('/flip',{method:'POST'}); }catch(e){} }
let ODO = null, CAR = null;
async function odoMode(m){ try{ await fetch('/odo/mode/'+m,{method:'POST'}); }catch(e){} ODO = m; odoPoll(); }
async function odoReset(){ if(!confirm('Reset the odometry map? It starts again from where the car is now.')) return;
  try{ await fetch('/odo/reset',{method:'POST'}); }catch(e){} }
const VMAX = 60;                                  // the speedometer's scale, cm/s
function gpt(v, r){ const a = (210 - 240 * Math.min(Math.max(v, 0), VMAX) / VMAX) * Math.PI / 180;
  return [100 + r * Math.cos(a), 100 - r * Math.sin(a)]; }
function garc(v0, v1, r){ const [x0,y0] = gpt(v0, r), [x1,y1] = gpt(v1, r);
  const big = (240 * (v1 - v0) / VMAX) > 180 ? 1 : 0; return 'M'+x0+' '+y0+' A'+r+' '+r+' 0 '+big+' 1 '+x1+' '+y1; }
(function(){ const NS = 'http://www.w3.org/2000/svg';
  $('spdArc').setAttribute('d', garc(0, VMAX, 78));
  for(let v = 0; v <= VMAX; v += 5){ const [x0,y0] = gpt(v, v % 10 ? 66 : 62), [x1,y1] = gpt(v, 70);
    const l = document.createElementNS(NS,'line'); l.setAttribute('x1',x0); l.setAttribute('y1',y0); l.setAttribute('x2',x1);
    l.setAttribute('y2',y1); l.setAttribute('stroke', v % 10 ? 'rgba(230,241,255,.35)' : '#e6f1ff'); l.setAttribute('stroke-width', v % 10 ? 1 : 2);
    $('spdTicks').appendChild(l);
    if(!(v % 20)){ const [tx,ty] = gpt(v, 50); const t = document.createElementNS(NS,'text'); t.setAttribute('x',tx);
      t.setAttribute('y',ty+4); t.setAttribute('text-anchor','middle'); t.setAttribute('font-size','10'); t.setAttribute('fill','#7dd3fc');
      t.textContent = v; $('spdTicks').appendChild(t); } }
  for(let a = 0; a < 360; a += 30){ const r = a * Math.PI / 180, l = document.createElementNS(NS,'line');
    l.setAttribute('x1', 70 + 50*Math.sin(r)); l.setAttribute('y1', 70 - 50*Math.cos(r));
    l.setAttribute('x2', 70 + 57*Math.sin(r)); l.setAttribute('y2', 70 - 57*Math.cos(r));
    l.setAttribute('stroke', a % 90 ? 'rgba(230,241,255,.35)' : '#7dd3fc'); l.setAttribute('stroke-width', a % 90 ? 1 : 2);
    $('hdgTicks').appendChild(l); } })();
function num(v, d, unit){ return (v === null || v === undefined) ? null : (v >= 0 && d !== 'abs' ? '' : '') + v.toFixed(d === 'abs' ? 0 : d) + unit; }
function put(id, txt, est){ const e = $(id); if(txt === null){ e.textContent = 'not available'; e.className = 'na'; }
  else { e.innerHTML = txt + (est ? '<em>estimated</em>' : ''); e.className = ''; } }
function dash(r){
  const v = r.speed_cm_s, ok = v !== null && v !== undefined && r.ready;
  const gear = !ok ? ['-', '#64748b'] : (r.motion === 'stop' ? ['P', '#ef4444'] : (r.motion === 'reverse' ? ['R', '#f5a524'] : ['D', '#22c55e']));
  $('spdGear').textContent = gear[0]; $('spdGear').setAttribute('fill', gear[1]);
  const col = !ok ? '#64748b' : (r.motion === 'reverse' ? '#f5a524' : '#38bdf8');
  const a = Math.abs(ok ? v : 0);
  $('spdVal').setAttribute('d', a > 0.3 ? garc(0, Math.min(a, VMAX), 78) : ''); $('spdVal').setAttribute('stroke', col);
  const ang = 240 * Math.min(a, VMAX) / VMAX - 120;
  $('spdNeedle').setAttribute('transform', 'rotate('+ang+' 100 100)'); $('spdNeedle').style.opacity = ok ? 1 : .25;
  $('spdNum').textContent = ok ? (v < -0.05 ? '\u2212' : '') + a.toFixed(1) : 'n/a';
  $('spdNum').setAttribute('fill', ok ? '#e6f1ff' : '#64748b');
  $('hdgArrow').setAttribute('transform', 'rotate('+(-r.heading_deg)+' 70 70)');
  $('hdgNum').innerHTML = (r.heading_deg > 0.5 ? '' : '') + Math.round(r.heading_deg) + '&#176;';
  const sg = v => (v > 0 ? '+' : (v < 0 ? '\u2212' : '')) + Math.abs(v);
  put('r_head', Math.round(r.heading_deg) + ' &#176; from the start');
  put('r_rate', r.rate_deg_s === null ? null : r.rate_deg_s.toFixed(0) + ' &#176;/s' + (Math.abs(r.rate_deg_s) >= 1 ? (r.rate_deg_s > 0 ? ' left' : ' right') : ''));
  put('r_dth', r.dtheta_deg.toFixed(2) + ' &#176;');
  put('r_yaw', (r.yaw_deg >= 0 ? '+' : '') + r.yaw_deg.toFixed(0) + ' &#176; (' + (r.yaw_deg / 360).toFixed(2) + ' turns)');
  put('r_laprot', r.lap_rotation_deg === null ? null : (r.lap_rotation_deg >= 0 ? '+' : '') + r.lap_rotation_deg.toFixed(0) + ' &#176;'
      + (r.hand_moved ? ' &middot; moved by hand' : ''));
  put('r_laperr', r.lap_err_mean_deg === null ? null : 'mean ' + r.lap_err_mean_deg.toFixed(1) + ' &#176; (' + (r.lap_err_mean_deg / 3.6).toFixed(2)
      + ' %), max ' + r.lap_err_max_deg.toFixed(1) + ' &#176; &middot; ' + r.laps_counted + ' laps');
  put('r_steer', r.steer_deg === null ? null : Math.abs(r.steer_deg).toFixed(0) + ' &#176; ' + (r.steer_deg >= 0 ? 'right' : 'left'), true);
  put('r_radius', r.radius_cm === null ? (ok && r.motion === 'forward' ? 'straight' : null) : r.radius_cm.toFixed(0) + ' cm');
  put('r_dist', r.dist_cm.toFixed(0) + ' cm');
  put('r_phase', r.phase === 'localized' ? ('lap ' + (r.lap_cm||0).toFixed(0) + ' cm &middot; lap ' + (Math.floor(r.laps)+1) + ' &middot; ' + r.fixes + ' fixes by sight')
      : 'learning the first lap');
  put('r_gap', r.raw_gap_cm === null ? null : r.raw_gap_cm.toFixed(0) + ' cm, ' + r.raw_gap_deg.toFixed(0) + ' &#176;');
  const c = CAR || {}, stopped = ok && r.motion === 'stop';
  put('r_stop', !stopped ? '-' : (c.reason || c.state || 'stopped'));
  put('r_pos', (r.x*100).toFixed(0) + ', ' + (r.y*100).toFixed(0) + ' cm');
  put('r_conf', Math.round(r.conf*100) + ' %' + (r.dropped ? ' &middot; ' + r.dropped + ' skipped' : ''));
  $('r_cbar').style.width = Math.round(r.conf*100) + '%';
  put('r_shadow', !r.shadow_mode ? null : (r.shadow_mode === 'map'
      ? 'wheel ' + r.shadow_wheel.toFixed(0) + ', speed ' + r.shadow_speed.toFixed(1) + ' (drive: ' + r.drive_wheel.toFixed(0) + ', ' + r.drive_speed.toFixed(1) + ')<em>shadow</em>'
      : (r.shadow_mode === 'lines' ? 'lines only' : 'would stop') + ' &middot; ' + r.shadow_reason + '<em>shadow</em>'));
  const L = r.laps_table || [];
  $('lapN').textContent = r.lap_count || 0;
  if(L.length) $('lapRows').innerHTML = L.slice().reverse().map(x => '<tr' + (x.note ? ' title="' + x.note + ': left out of the mean"' : '')
      + '><td>' + x.lap + (x.note ? ' <span style="color:#f5a524">hand</span>' : '') + '</td><td>' + x.time_s.toFixed(1) + '</td><td>'
      + x.length_cm.toFixed(0) + '</td><td>' + x.turn_deg.toFixed(1) + '&#176;</td><td>' + x.true_deg.toFixed(1) + '&#176;</td><td class="'
      + (Math.abs(x.err_deg) > 18 ? 'bad' : '') + '">' + (x.err_deg >= 0 ? '+' : '') + x.err_deg.toFixed(1) + '&#176;</td><td>'
      + (x.err_pct >= 0 ? '+' : '') + x.err_pct.toFixed(2) + '</td><td>' + x.closure_cm.toFixed(0) + '</td></tr>').join('');
}
async function home(c){
  try{ const r = await (await fetch('/odo/home/'+c,{method:'POST'})).json(); if(r.why) alert(r.why); }catch(e){} odoPoll(); }
function homeDash(h){
  if(!h){ for(const k of ['h_state','h_dist','h_passes','h_conf','h_rth']) put(k, null); return; }
  const NAME = {'LEARNING':'Learning','TRACKING':'Tracking','HOME DETECTED':'Home Detected','RETURNING HOME':'Returning Home',
    'RELOCALIZING':'Relocalizing','HOME REACHED':'Home Reached','LOST':'Localization Lost'};
  put('h_state', (NAME[h.state] || h.state) + (h.message && h.message !== NAME[h.state] ? ' &middot; ' + h.message : '')
      + (h.checking ? ' &middot; home view seen, checking the road shape' : ''));
  put('h_dist', h.dist_cm === null ? null : h.dist_cm.toFixed(0) + ' cm along the lap');
  put('h_passes', h.passes + (h.last ? ' &middot; last: raw turn error ' + h.last.raw_heading_err_deg.toFixed(1) + ' &#176;, raw closure '
      + h.last.raw_closure_cm.toFixed(0) + ' cm' : ''));
  put('h_conf', Math.round(100 * (h.conf || h.last_conf || 0)) + ' %' + (h.conf ? ' (now)' : (h.last_conf !== null ? ' (last pass)' : '')));
  const ret = h.state === 'RETURNING HOME' || h.state === 'RELOCALIZING' || (h.state === 'LOST' && h.rth_speed !== null) || h.state === 'HOME REACHED';
  put('h_rth', h.refused ? h.refused : (!ret ? 'off' : (h.reason + (h.rth_speed !== null ? ' &middot; would send speed ' + h.rth_speed.toFixed(1) : '')
      + '<em>shadow</em>')));
  $('b_homeX').style.display = ret ? '' : 'none';
}
async function odoPoll(){
 try{
  const o = await (await fetch('/odo')).json();
  $('odoBar').style.display = o.on ? '' : 'none';
  if(!o.on) return;
  ODO = o.mode;
  for(const m of ['city','odometry']) $('m_'+m).classList.toggle('on', o.mode===m);
  const city = o.mode === 'city';
  $('odoDash').style.display = city ? 'none' : '';
  $('b_odoReset').style.display = city ? 'none' : '';
  $('b_home').style.display = city ? 'none' : ''; $('b_setHome').style.display = city ? 'none' : '';
  if(city) $('b_homeX').style.display = 'none';
  $('b_flip').style.display = city ? '' : 'none';
  $('mapTitle').textContent = city ? 'The city from above' : 'Live Odometry';
  if(!city){ dash(o.r); homeDash(o.r.home); }
 }catch(e){}
}
setInterval(odoPoll, 200); odoPoll();
document.addEventListener('keydown', e => {
  if(e.target.tagName==='INPUT') return;
  const k = {r:'red',y:'yellow',g:'green',a:'timer',p:'pedestrian',s:'slow',o:'obstacle',x:'reset',' ':'emergency',c:'oncoming',w:'crowd',b:'bike',l:'live'}[e.key.toLowerCase()];
  if(k){ e.preventDefault(); cmd(k); } });
function cap(s){ return s ? s.charAt(0).toUpperCase()+s.slice(1) : s; }
const LIGHT = {red:['Red','The car stops'],yellow:['Yellow','The car slows down'],green:['Green','The car drives']};
const LCOL = {red:'var(--red)',yellow:'var(--amber)',green:'var(--green)'};
function kind(st){ return /DRIV/.test(st) ? 'go' : (/STOP|LOST|BLOCK/.test(st) ? 'stop' : 'wait'); }
async function poll(){
 try{
  const s = await (await fetch('/status')).json(); CAR = s.car;
  $('conn').innerHTML = '<span class="dot"></span>connected';
  $('source').textContent = s.source;
  $('videoCard').style.display = s.has_video ? '' : 'none';
  document.querySelector('main').classList.toggle('novideo', !s.has_video);
  $('b_fin').style.display = s.can_finish ? '' : 'none';
  if($('m_city')) $('m_city').style.display = s.has_city_map ? '' : 'none';
  $('mapHint').textContent = (s.odo_mode && s.odo_mode !== 'city')
    ? 'Car camera only (no GPS, no outside camera). First lap: the path is learned; it closes only when the camera recognises a place it saw. Then the car is localized on the learned lap by sight. Raw drift = how far the uncorrected odometry is from that. Steering is estimated (wheelbase 4.4 cm).'
    : s.place ? ('The map follows the car (its turns, seen by the camera). Stop line in '
      + Math.round(s.place.stop_cm) + ' cm, zebra crossing in ' + Math.round(s.place.cross_cm) + ' cm. Click to correct.')
    : "Finding where the car is: it learns from the car's turns (drive a little). Click the map to help.";
  $('mapCard').style.display = s.has_map ? '' : 'none';
  $('obsHint').style.display = s.source === 'simulator' ? 'none' : 'block';
  for(const c of ['red','yellow','green']){ $('l_'+c).classList.toggle('lit', s.light===c); $('b_'+c).classList.toggle('on', s.light===c && !s.timer); }
  const L = LIGHT[s.light] || ['-',''];
  $('lightTxt').textContent = L[0]; $('lightSub').textContent = L[1];
  $('lightMode').textContent = s.timer ? 'automatic' : 'manual';
  $('hLightTxt').textContent = L[0]; $('hLightDot').style.background = LCOL[s.light] || 'var(--mute)';
  $('b_timer').classList.toggle('on', s.timer); $('b_slow').classList.toggle('on', s.slow_zone);
  $('b_em').classList.toggle('on', s.emergency); $('b_obs').classList.toggle('on', s.obstacle);
  $('b_ped').classList.toggle('on', s.pedestrian_s>0);
  $('b_onc').classList.toggle('on', s.oncoming!==null && s.oncoming!==undefined);
  $('b_live').classList.toggle('on', !!s.live);
  $('b_ped').firstChild.textContent = s.pedestrian_s>0 ? 'Crossing '+s.pedestrian_s.toFixed(1)+'s' : 'Pedestrian';
  const c = s.car, w = c.wheel;
  const dir = w<45 ? 'L' : (w>55 ? 'R' : '');
  $('wFill').style.left = Math.min(50,w)+'%'; $('wFill').style.width = Math.abs(w-50)+'%';
  $('wVal').textContent = Math.round(w)+'% '+dir;
  $('sFill').style.width = Math.min(100, Math.abs(c.speed)/25*100)+'%';
  $('sFill').style.background = c.speed<0 ? 'var(--amber)' : 'var(--accent)';
  $('sVal').textContent = c.speed.toFixed(1)+'%';
  $('hSpeed').textContent = (c.speed<0 ? 'reverse ' : 'speed ') + Math.abs(c.speed).toFixed(1)+' %';
  let st = c.state || (c.speed>0 ? 'DRIVING' : 'STOPPED');
  if(st==='TRACKING') st = c.speed>0 ? 'DRIVING' : (c.speed<0 ? 'REVERSING' : 'STOPPED');
  if(c.reason && /going round/i.test(c.reason)) st = 'GOING ROUND';
  for(const id of ['chip','hChip']){ $(id).textContent = st; $(id).className = 'chip '+kind(st); }
  $('reason').textContent = c.reason ? cap(c.reason) : (c.state==='HOLD' ? 'Line not seen: holding the last decision' : (c.state==='LOST' ? 'Line lost' : 'Following the lane'));
  const m = s.metrics || {};
  put('m_obs', m.obstacle_cm === null || m.obstacle_cm === undefined ? 'none in the path'
      : m.obstacle_cm.toFixed(1) + ' cm from the bumper', m.obstacle_est);
  put('m_state', m.drive_state ? m.drive_state + (m.drive_reason ? ' &middot; ' + cap(m.drive_reason) : '') : null);
  put('m_dev', m.lane_dev_cm === null || m.lane_dev_cm === undefined ? 'n/a'
      : (m.lane_dev_cm > 0 ? '+' : (m.lane_dev_cm < 0 ? '\u2212' : '')) + Math.abs(m.lane_dev_cm).toFixed(1) + ' cm'
        + (Math.abs(m.lane_dev_cm) >= 0.5 ? (m.lane_dev_cm > 0 ? ' right of centre' : ' left of centre') : ' centred'));
  const nob = m.no_bypass_reason || '';
  $('m_nobL').style.display = nob ? '' : 'none'; $('m_nob').style.display = nob ? '' : 'none';
  if(nob) put('m_nob', cap(nob));
  $('log').innerHTML = s.events.map(e => '<li><span>'+e[0].toFixed(1)+'s</span>'+e[1]+'</li>').join('');
 }catch(e){ $('conn').innerHTML = '<span class="dot" style="background:var(--red)"></span>not connected'; }
}
setInterval(poll, 200); poll();
/* 30-12: the pictures come one by one (not one endless stream): after any break in the connection the
   next request brings the picture back by itself, and no connection stays open */
function pictures(img, which, fps){
 let seen = -1, url = null;
 async function next(){
  const t0 = performance.now();
  try{
   const r = await fetch('/frame/'+which+'?after='+seen, {cache:'no-store'});
   if(r.status === 200){
    seen = +(r.headers.get('X-Seq') || seen);
    const u = URL.createObjectURL(await r.blob());
    img.src = u; if(url) URL.revokeObjectURL(url); url = u;
   }
  }catch(e){ await new Promise(ok => setTimeout(ok, 500)); }
  setTimeout(next, Math.max(0, 1000/fps - (performance.now() - t0)));
 }
 next();
}
pictures($('videoImg'), 'video', 20); pictures($('mapImg'), 'map', 8);
</script>
""" + r"""<!-- 02-01: Finish Drive: the end of the run step by step, then the report in this same tab -->
<style>
 #fin{position:fixed;inset:0;z-index:50;display:none;place-items:center;background:rgba(2,6,16,.72);backdrop-filter:blur(8px)}
 #fin .box{width:min(460px,92vw);padding:22px 24px}
 #fin h2{margin:0 0 4px;font-size:15px;letter-spacing:2px;text-transform:uppercase;color:#7dd3fc}
 #fin .steps{list-style:none;margin:16px 0 8px;padding:0;max-height:none}
 #fin .steps li{display:flex;align-items:center;gap:12px;padding:9px 0;border-bottom:1px solid var(--line);font-size:14px;color:var(--faint)}
 #fin .steps li:last-child{border-bottom:0}
 #fin .steps li b{font-weight:600} #fin .steps li span{min-width:0;margin-left:auto;color:var(--faint);font-size:12px}
 #fin .ic{width:18px;height:18px;border-radius:50%;border:2px solid var(--line2);flex:none;display:grid;place-items:center}
 #fin li.now{color:var(--text)} #fin li.now .ic{border-color:#38bdf8;border-top-color:transparent;animation:spin .8s linear infinite}
 #fin li.done{color:var(--mute)} #fin li.done .ic{border-color:var(--green);background:var(--green)}
 #fin li.done .ic::after{content:"";width:5px;height:9px;border:solid #031; border-width:0 2px 2px 0;transform:translate(0,-1px) rotate(45deg)}
 #fin li.bad{color:#fecaca} #fin li.bad .ic{border-color:var(--red);background:var(--red)}
 @keyframes spin{to{transform:rotate(360deg)}}
 #fin .bar{margin-top:6px} #fin .bar .fill{left:0}
 #fin .err{display:none;margin-top:12px;padding:10px 12px;border-radius:10px;border:1px solid rgba(239,68,68,.45);
  background:rgba(239,68,68,.1);color:#fecaca;font-size:13px}
 #fin .acts{display:none;gap:8px;margin-top:14px} #fin .where{color:var(--faint);font-size:12px;margin-top:10px;word-break:break-all}
</style>
<div id="fin" role="dialog" aria-modal="true" aria-labelledby="finT"><section class="panel box">
 <h2 id="finT">Finishing the drive</h2><div class="sub" id="finSub">The car stops first. Please keep this tab open.</div>
 <ul class="steps" id="finSteps"></ul>
 <div class="bar"><div class="fill" id="finFill" style="width:0"></div></div>
 <div class="err" id="finErr"></div>
 <div class="acts" id="finActs"><button id="finRetry" onclick="finRetry()">Retry</button>
  <button id="finOpenBtn" onclick="finGo()">Open the report</button><button class="ghost" onclick="finLast()">View Last Report</button></div>
 <div class="where" id="finWhere"></div>
</section></div>
<script>
const FIN = {mine:false, shown:false, fails:0, t_stage:0, stage:'', timer:null, gone:false};
const FSTEPS = [['stopping','Stopping Vehicle'],['saving','Saving Recording'],['odometry','Processing Odometry'],
  ['report','Generating Report'],['ready','Report Ready']];
function finOpen(){ if(FIN.shown) return; FIN.shown = true; $('fin').style.display = 'grid';
  $('finSteps').innerHTML = FSTEPS.map(s => '<li id="fs_'+s[0]+'"><i class="ic"></i><b>'+s[1]+'</b><span></span></li>').join('');
  if(!FIN.timer) FIN.timer = setInterval(finPoll, 500); }
function finShow(s){
  const k = FSTEPS.findIndex(x => x[0] === (s.stage === 'error' ? s.failed : s.stage));
  FSTEPS.forEach((x, i) => { const li = $('fs_'+x[0]); if(!li) return;
    li.className = i < k || s.stage === 'ready' ? 'done' : (i === k ? (s.stage === 'error' ? 'bad' : 'now') : '');
    const t = (s.times || {})[x[0]]; li.querySelector('span').textContent = t === undefined ? '' : t.toFixed(1) + ' s'; });
  $('finFill').style.width = (s.stage === 'ready' ? 100 : Math.max(0, k) / (FSTEPS.length - 1) * 100) + '%';
  $('finFill').style.background = s.stage === 'error' ? 'var(--red)' : (s.stage === 'ready' ? 'var(--green)' : 'var(--accent)');
  $('finWhere').textContent = s.folder ? 'Recording and raw data: ' + s.folder : '';
  const err = s.stage === 'error' || FIN.gone;
  $('finErr').style.display = err ? 'block' : 'none';
  $('finActs').style.display = err || (s.stage === 'ready' && !FIN.mine) ? 'flex' : 'none';
  $('finRetry').style.display = err ? '' : 'none'; $('finOpenBtn').style.display = s.stage === 'ready' ? '' : 'none';
  if(s.stage === 'error') $('finErr').textContent = s.error + ' The recording and the raw data are kept. Press Retry to try again.';
  $('finT').textContent = s.stage === 'ready' ? 'Report ready' : (err ? 'The report could not be made' : 'Finishing the drive');
  $('finSub').textContent = s.stage === 'ready' ? 'Opening the report in this tab...' : (err ? '' : 'The car stops first. Please keep this tab open.');
}
async function finPoll(){
  let s;
  try{ s = await (await fetch('/finish/status', {cache:'no-store'})).json(); FIN.fails = 0; }
  catch(e){ if(!FIN.shown) return; if(++FIN.fails >= 40 && !FIN.gone){ FIN.gone = true;       // 20 s with no answer
      finShow({stage:'error', failed:FIN.stage || 'saving', error:'The drive program stopped answering.', folder:''}); } return; }
  if(FIN.gone){ FIN.gone = false; }
  if(s.stage === 'idle'){ if(FIN.shown && !FIN.mine){ $('fin').style.display = 'none'; FIN.shown = false; } return; }
  if(!FIN.shown){ FIN.mine = s.stage !== 'ready'; finOpen(); }
  if(s.stage !== FIN.stage){ FIN.stage = s.stage; FIN.t_stage = performance.now(); }
  finShow(s);
  if(s.stage === 'ready' && FIN.mine){ clearInterval(FIN.timer); FIN.timer = null; setTimeout(finGo, 600); }
}
function finGo(){ location.replace('/report/report.html'); }
function finLast(){ location.href = '/last/report.html'; }
async function finRetry(){ FIN.mine = true; FIN.gone = false; $('finErr').style.display = 'none';
  try{ await fetch('/finish/retry', {method:'POST'}); }catch(e){} if(!FIN.timer) FIN.timer = setInterval(finPoll, 500); finPoll(); }
setInterval(() => { if(!FIN.shown) finPoll(); }, 1000);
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
        self.on_finish = None                # set by the live drive: ends the run (no camera window to press q in)
        self.view = None                     # tools.city_view.CityView: the map from above (real car / replay)
        self.odo_view = None                 # tools.odometry_live.OdometryMapView: the same card, with the odometry
        # 02-01: Finish Drive -> stopping, saving, odometry, report, ready (or error); the report served from here
        self.finish_state = {"stage": "idle", "failed": "", "error": "", "folder": "", "times": {}}
        self._fin_t0 = None
        self.finish_pressed = False
        self.run_folder: Path | None = None  # the run's folder, once it is saved
        self.outputs = Path(__file__).resolve().parents[1] / "outputs"
        self.on_retry = None                 # set by the drive: makes the report again
        self.report_seen = threading.Event()
        self.closed = threading.Event()      # Close Report pressed
        self.last_poll = 0.0                 # the drive page asked for the finish state (monotonic)
        self.last_ping = 0.0                 # the report page is open (monotonic)
        self.port = 8010
        self.app = self._make_app()
        self._server = None

    def set_stage(self, stage: str, error: str = "") -> None:
        """The end of the run, for the Finish Drive screen: each step's time is from the Finish press."""
        now = time.monotonic()
        if self._fin_t0 is None:
            self._fin_t0 = now
        st = self.finish_state
        if stage == "error":
            st["failed"] = st["stage"] if st["stage"] not in ("idle", "error") else "report"
            st["error"] = error
        else:
            st["error"] = ""
            st["failed"] = ""
            st["times"][stage] = round(now - self._fin_t0, 1)
        st["stage"] = stage
        if self.run_folder is not None:
            st["folder"] = str(self.run_folder)

    def _last_report_folder(self) -> Path | None:
        """The newest report.html under outputs/ (a run folder, or a replay's folder)."""
        best = None
        for p in self.outputs.glob("*/report.html"):
            if best is None or p.stat().st_mtime > best.stat().st_mtime:
                best = p
        return best.parent if best is not None else None

    def _serve_file(self, folder: Path | None, name: str):
        import re
        if folder is None or not re.fullmatch(r"[A-Za-z0-9_.\-]+", name) or name.startswith("."):
            raise HTTPException(404, "not found")
        p = (folder / name).resolve()
        if p.parent != folder.resolve() or not p.is_file():
            raise HTTPException(404, "not found")
        self.last_ping = time.monotonic()
        if name == "report.html":
            self.report_seen.set()
        kind = {".html": "text/html; charset=utf-8", ".csv": "text/csv", ".json": "application/json",
                ".png": "image/png", ".mp4": "video/mp4"}.get(p.suffix.lower(), "application/octet-stream")
        headers = {"Cache-Control": "no-store"}
        if p.suffix.lower() in (".csv", ".json"):
            headers["Content-Disposition"] = f'attachment; filename="{name}"'
        return FileResponse(p, media_type=kind, headers=headers)

    def publish(self, overlay_bgr: np.ndarray) -> None:
        """The drive loop's latest picture (with the lines). Encoded once here, served to every viewer."""
        ok, buf = cv2.imencode(".jpg", overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()
                self._seq += 1

    def publish_map(self, map_bgr) -> None:
        """The map from above (the simulator draws its own; with the car the app's thread draws it).
        JPEG bytes are passed on as they are (the Live Odometry map is drawn and encoded in its own process)."""
        if isinstance(map_bgr, (bytes, bytearray)):
            with self._lock:
                if self._map_jpeg is not map_bgr:
                    self._map_jpeg = bytes(map_bgr)
                    self._map_seq += 1
            return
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
                    self.publish_map(self.view.render(time.monotonic()))
                except Exception as e:                       # the map must never stop the car
                    print("city map:", e)
                time.sleep(1.0 / fps)
        threading.Thread(target=loop, daemon=True, name="city-map").start()

    def show_odometry(self, view, fps: float = 8.0) -> None:
        """The map card switches between the city and the Live Odometry map."""
        self.odo_view = view
        if self.view is None:
            self.show_map(view, fps)
        else:
            self.view = view                  # the running drawing thread picks it up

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
            s["can_finish"] = self.on_finish is not None
            s["odo_mode"] = None if self.odo_view is None else self.odo_view.mode
            s["has_city_map"] = self.odo_view is None or self.odo_view.city_view is not None
            return s

        @app.get("/odo")
        def odo():
            """The Live Odometry readings: speed, heading, turn rate, steering (estimated), distance, confidence."""
            if self.odo_view is None:
                return {"on": False}
            return {"on": True, "mode": self.odo_view.mode, "r": self.odo_view.odo.status()}

        @app.post("/odo/mode/{mode}")
        def odo_mode(mode: str):
            if self.odo_view is None:
                raise HTTPException(404, "no odometry in this run")
            try:
                self.odo_view.set_mode(mode)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return {"ok": True, "mode": mode}

        @app.post("/odo/reset")
        def odo_reset():
            if self.odo_view is None:
                raise HTTPException(404, "no odometry in this run")
            self.odo_view.reset()
            self.city.log("Odometry map reset: it starts again from here")
            return {"ok": True}

        @app.post("/odo/home/{what}")
        def odo_home(what: str):
            """Return to Home (shadow mode): set (only while the car stands), return, cancel."""
            if self.odo_view is None:
                raise HTTPException(404, "no odometry in this run")
            try:
                self.odo_view.odo.home(what)
            except ValueError as e:
                raise HTTPException(400, str(e))
            self.city.log({"set": "Set Home asked", "return": "Return Home asked (shadow mode: shown, not sent)",
                           "cancel": "Return Home cancelled"}[what])
            return {"ok": True, "why": ""}

        @app.post("/finish")
        def finish():
            """End the live run (the drive program stops the car and saves the videos). Pressed twice: once."""
            if self.on_finish is None:
                return {"ok": False}
            if not self.finish_pressed:
                self.finish_pressed = True
                self.city.log("Finish drive pressed: stopping and saving")
                if self.finish_state["stage"] == "idle":
                    self.set_stage("stopping")
                self.on_finish()
            return {"ok": True}

        @app.get("/finish/status")
        def finish_status():
            self.last_poll = time.monotonic()
            return dict(self.finish_state)

        @app.post("/finish/retry")
        def finish_retry():
            """Make the report again (the saved run is not touched)."""
            if self.finish_state["stage"] != "error" or self.on_retry is None:
                return {"ok": False}
            threading.Thread(target=self.on_retry, daemon=True, name="report-retry").start()
            return {"ok": True}

        @app.get("/report")
        def report_home():
            return RedirectResponse("/report/report.html")

        @app.get("/report/{name}")
        def report_file(name: str):
            """This run's report and its files (the report's CSV links are relative)."""
            if name == "alive":
                self.last_ping = time.monotonic()
                return {"ok": True}
            return self._serve_file(self.run_folder, name)

        @app.post("/report/close")
        def report_close():
            self.closed.set()
            return {"ok": True}

        @app.get("/last/{name}")
        def last_file(name: str):
            """View Last Report: the newest report.html in outputs/."""
            return self._serve_file(self._last_report_folder(), name)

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
            if self.view is not None and getattr(self.view, "loc", None) is not None:
                self.view.loc.flip()
                self.city.log("Map: the car's direction switched")
            return {"ok": self.view is not None}

        @app.post("/city/{cmd}")
        def command(cmd: str):
            try:
                return self.city.command(cmd)
            except ValueError as e:
                raise HTTPException(400, str(e))

        @app.get("/frame/{which}")
        def frame(which: str, after: int = -1):
            """The latest picture (video or map); waits up to 0.5 s for one newer than `after`."""
            t_end = time.monotonic() + 0.5
            while True:
                with self._lock:
                    jpg, seq = (self._jpeg, self._seq) if which == "video" else (self._map_jpeg, self._map_seq)
                if (jpg is not None and seq != after) or time.monotonic() >= t_end:
                    break
                time.sleep(0.01)
            if jpg is None:
                return Response(status_code=204)
            return Response(jpg, media_type="image/jpeg", headers={"X-Seq": str(seq), "Cache-Control": "no-store"})

        @app.get("/video")
        def video():
            return StreamingResponse(self._stream("video"), media_type="multipart/x-mixed-replace; boundary=f")

        return app

    def start(self, port: int = 8010) -> None:
        """Serve the page in a background thread (the drive loop keeps the main thread)."""
        import uvicorn
        self.port = port
        config = uvicorn.Config(self.app, host="0.0.0.0", port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        threading.Thread(target=self._server.run, daemon=True, name="city-app").start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
