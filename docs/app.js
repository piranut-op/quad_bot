"use strict";
// Quad-Bot operator console client. Polls /api/state + /api/lidar + /api/map,
// streams the camera as an <img> MJPEG, and POSTs operator commands to /api/cmd.
const $ = s => document.querySelector(s);
// API base: "" = same-origin (the local Flask page). A remote console (GitHub
// Pages) sets window.API_BASE = "http://127.0.0.1:8080" so every call targets the
// locally-running backend.
const API = (typeof window !== "undefined" && window.API_BASE) || "";
const post = (body) => fetch(API+"/api/cmd", {method:"POST", headers:{"Content-Type":"application/json"},
                                          body:JSON.stringify(body)}).catch(()=>{});
const jpost = (url, body) => fetch(API+url, {method:"POST", headers:{"Content-Type":"application/json"},
                                        body:JSON.stringify(body||{})}).then(r=>r.json()).catch(()=>({}));
// the camera <img> streams from the API base (local: unchanged "/api/camera")
{ const _cam = document.getElementById("cam"); if(_cam) _cam.src = API + "/api/camera"; }

let S = {};                       // latest telemetry
const EXT = CFG.mapping.size_m;   // [xmin,xmax,ymin,ymax]
let tool = "waypoint";
let recording = false;
let arucoOn = true;

// ---------------- teleop (keyboard + on-screen dpad + virtual joysticks) ----------------
const keys = new Set();
const KEYMAP = {  // key -> [axis, value];  axis 0=vx,1=vy,2=yaw
  "W":[0,1], "S":[0,-1], "A":[1,1], "D":[1,-1], "Q":[2,1], "E":[2,-1] };
const JCFG = (CFG.gui && CFG.gui.joystick) || {deadzone:0.12, rate_hz:20};
const joy = { L:{x:0,y:0,held:false}, R:{x:0,y:0,held:false} };   // normalized -1..1

// sticks/teleop are LIVE only during manual driving: powered, not e-stopped,
// and not in an autonomous state (auto/follow). idle/teleop/mapping are manual.
function sticksActive(){ return !!S.power && !S.estop && S.mode!=="auto" && S.mode!=="follow"; }

// unified command = keyboard, with a held joystick OVERRIDING its axes
function currentTeleop(){
  const t=[0,0,0];
  for(const k of keys){ const m=KEYMAP[k]; if(m) t[m[0]]+=m[1]; }
  if(joy.L.held){ t[0] = -joy.L.y; t[1] = -joy.L.x; }   // up=+fwd, left=+strafe
  if(joy.R.held){ t[2] = -joy.R.x; }                    // right stick right = turn right
  return t.map(v=> Math.max(-1, Math.min(1, v)));
}
function emitTeleop(){ const t=currentTeleop(); post({mode:"teleop", teleop:t}); readouts(t); }
function readouts(t){
  t = t || currentTeleop();
  $("#joy-left-read").textContent = `vx ${t[0].toFixed(2)} · vy ${t[1].toFixed(2)}`;
  $("#joy-right-read").textContent = `yaw ${t[2].toFixed(2)}`;
}
// keyboard
function keyDown(k){
  k=k.toUpperCase();
  if(k===" "){ toggleEstop(true); return; }
  if(KEYMAP[k] && !keys.has(k)){ keys.add(k); emitTeleop(); }
}
function keyUp(k){ k=k.toUpperCase(); if(keys.delete(k)) emitTeleop(); }
document.addEventListener("keydown", e=>{ if(e.repeat) return;
  if(e.key===" "){e.preventDefault(); keyDown(" ");} else keyDown(e.key); });
document.addEventListener("keyup", e=> keyUp(e.key));
// on-screen dpad mirrors the keys
document.querySelectorAll(".dp").forEach(b=>{
  const k=b.dataset.k;
  const dn=e=>{e.preventDefault(); if(k===" ") post({behavior:"stop"}); else keyDown(k);};
  const up=e=>{e.preventDefault(); if(k!==" ") keyUp(k);};
  b.addEventListener("mousedown",dn); b.addEventListener("mouseup",up);
  b.addEventListener("mouseleave",up); b.addEventListener("touchstart",dn); b.addEventListener("touchend",up);
});

// ---- virtual joysticks (Pointer Events + capture, multi-touch, 20 Hz sample) ----
const KNOB_TRAVEL = 28;   // viewBox units: knob edge reaches the ring at full deflection
let jpump = null;
function startPump(){ if(!jpump) jpump = setInterval(pump, 1000/(JCFG.rate_hz||20)); }
function pump(){
  if(!joy.L.held && !joy.R.held){ clearInterval(jpump); jpump=null; return; }
  if(!sticksActive()){ releaseAll(); return; }   // e-stop/off/auto mid-drag -> zero now
  emitTeleop();
}
function releaseAll(){
  ["L","R"].forEach(s=>{ joy[s].held=false; joy[s].x=0; joy[s].y=0; });
  document.querySelectorAll(".joy").forEach(el=>{ el.classList.remove("held");
    const kn=el.querySelector(".joy-knob"); kn.setAttribute("cx",50); kn.setAttribute("cy",50); });
  if(jpump){ clearInterval(jpump); jpump=null; }
  emitTeleop();
}
document.querySelectorAll(".joy").forEach(el=>{
  const s = el.dataset.stick, horiz = (s==="R");
  const svg = el.querySelector(".joy-svg"), knob = el.querySelector(".joy-knob");
  let pid = null;
  function apply(nx, ny){
    if(horiz) ny = 0;
    knob.setAttribute("cx", 50 + nx*KNOB_TRAVEL);   // knob follows pointer (raw)
    knob.setAttribute("cy", 50 + ny*KNOB_TRAVEL);
    let cx = nx, cy = ny;
    if(Math.hypot(nx, ny) < JCFG.deadzone){ cx = 0; cy = 0; }   // deadzone -> zero command
    joy[s].x = cx; joy[s].y = cy;
  }
  function fromEvent(e){
    const r = svg.getBoundingClientRect(), R = r.width/2;
    let dx = (e.clientX-(r.left+R))/R, dy = (e.clientY-(r.top+R))/R;
    if(horiz) dy = 0;
    const mag = Math.hypot(dx, dy);
    if(mag > 1){ dx/=mag; dy/=mag; }   // clamp to outer radius
    return [dx, dy];
  }
  svg.addEventListener("pointerdown", e=>{
    if(!sticksActive() || pid!==null) return;
    e.preventDefault(); pid = e.pointerId;
    try{ svg.setPointerCapture(pid); }catch(_){}
    joy[s].held = true; el.classList.add("held");
    apply(...fromEvent(e)); startPump(); emitTeleop();
  });
  svg.addEventListener("pointermove", e=>{ if(pid===e.pointerId) apply(...fromEvent(e)); });
  const release = e=>{
    if(pid!==e.pointerId) return;
    try{ svg.releasePointerCapture(pid); }catch(_){}
    pid = null; joy[s].held = false; el.classList.remove("held");
    knob.setAttribute("cx",50); knob.setAttribute("cy",50); joy[s].x=0; joy[s].y=0;   // spring back
    emitTeleop();   // that axis -> zero immediately
  };
  svg.addEventListener("pointerup", release);
  svg.addEventListener("pointercancel", release);
});

// ---------------- top controls ----------------
$("#btn-power").onclick = ()=> post({power: !(S.power)});
function toggleEstop(force){ const on = force!==undefined ? force : !(S.estop); post({estop:on}); }
$("#btn-estop").onclick = ()=> toggleEstop();
$("#btn-report").onclick = async ()=>{ const r=await jpost("/api/report"); if(r.ok) window.open(API+r.path,"_blank"); else alert("No report yet - run or finish a mission first."); };
document.querySelectorAll(".mode").forEach(b=> b.onclick=()=>{
  const md=b.dataset.mode;
  if(md==="stand") post({behavior:"stand"}); else post({mode:md});
});

// ---------------- gait selector ----------------
const GAITS=[["walk",""],["trot",""],["pace","unstable"],["bound","unstable"],["gallop","unstable"]];
const gc=$("#gaits");
GAITS.forEach(([g,cls])=>{ const b=document.createElement("button");
  b.className="btn "+cls; b.textContent=g; b.dataset.gait=g;
  if(cls) b.title="Unstable in the base M3 controller - may fall (see README).";
  b.onclick=()=>post({gait:g}); gc.appendChild(b); });

// ---------------- sliders ----------------
$("#sp-speed").oninput = e=>{ $("#sp-speed-v").textContent=e.target.value+"%"; post({speed:e.target.value/100}); };
const HR=CFG.controller.pose_height_range, RP=CFG.controller.pose_rp_range_deg;
function setupPose(){
  const h=$("#ps-h"); h.min=HR[0]*100; h.max=HR[1]*100; h.value=CFG.controller.stand_height*100;
  const r=$("#ps-r"), p=$("#ps-p"), y=$("#ps-y");
  r.min=-RP;r.max=RP;r.value=0; p.min=-RP;p.max=RP;p.value=0; y.min=-180;y.max=180;y.value=0;
  const upd=()=>{ $("#ps-h-v").textContent=(h.value/100).toFixed(2)+"m";
    $("#ps-r-v").textContent=r.value+"°"; $("#ps-p-v").textContent=p.value+"°"; $("#ps-y-v").textContent=y.value+"°";
    post({pose:{height:h.value/100, roll:+r.value, pitch:+p.value, yaw:+y.value}}); };
  [h,r,p,y].forEach(el=>el.oninput=upd); upd();
}
setupPose();
$("#ps-reset").onclick=()=>{ $("#ps-h").value=CFG.controller.stand_height*100;
  ["#ps-r","#ps-p","#ps-y"].forEach(s=>$(s).value=0); $("#ps-h").oninput(); };
$("#chk-careful").onchange = e=> post({careful:e.target.checked});

// ---------------- behaviors ----------------
document.querySelectorAll("[data-beh]").forEach(b=> b.onclick=()=>{
  if(b.dataset.beh==="home") post({mission:"return_home"}); else post({behavior:b.dataset.beh}); });

// ---------------- perception buttons (CP5) ----------------
$("#btn-snap").onclick = async ()=>{ const r=await jpost("/api/snapshot");
  flash($("#btn-snap"), r.ok? "Saved":"n/a"); };
$("#btn-rec").onclick = async ()=>{ recording=!recording; const r=await jpost("/api/record",{on:recording});
  recording=!!r.recording; $("#btn-rec").classList.toggle("active",recording);
  $("#btn-rec").textContent = recording? "⏹ Stop":"⏺ Record"; };
$("#chk-aruco").onchange = e=> arucoOn=e.target.checked;
function flash(el,txt){ const o=el.textContent; el.textContent=txt; setTimeout(()=>el.textContent=o,700); }

// ---------------- waypoint / zone tools ----------------
document.querySelectorAll(".tool").forEach(b=> b.onclick=()=>{
  document.querySelectorAll(".tool").forEach(x=>x.classList.remove("active"));
  b.classList.add("active"); tool=b.dataset.tool; });
$("#wp-exec").onclick=()=>post({mission:"execute", patrol:$("#wp-patrol").checked});
$("#wp-pause").onclick=()=>post({mission:"pause"});
$("#wp-resume").onclick=()=>post({mission:"resume"});
$("#wp-abort").onclick=()=>post({mission:"abort"});
$("#wp-clear").onclick=()=>jpost("/api/waypoints",{op:"clear"});
$("#zone-clear").onclick=()=>jpost("/api/zones",{op:"clear"});
$("#wp-patrol").onchange=e=>post({mission:"patrol", patrol:e.target.checked});

// ---------------- map manager (save / load / delete / explore) ----------------
const jget = (url)=> fetch(API+url).then(r=>r.json()).catch(()=>({}));
let exploring = false;
async function refreshMaps(){
  const r = await jget("/api/maps");
  const sel = $("#mm-list"), cur = sel.value;
  sel.innerHTML = (r.maps||[]).map(m=>`<option ${m===r.loaded?"selected":""}>${m}</option>`).join("");
  if(cur && (r.maps||[]).includes(cur)) sel.value = cur;
  $("#mm-mode").textContent = (r.mode||"").toUpperCase();
}
$("#mm-save").onclick = async ()=>{
  const name = ($("#mm-name").value.trim()) || "map";
  const b = $("#mm-save"); b.disabled = true; b.textContent = "…saving";
  const r = await jpost("/api/map_save", {name});
  b.disabled = false; b.textContent = "💾 Save";
  if(r.ok){ $("#mm-name").value = ""; refreshMaps(); } else alert("Map save failed");
};
$("#mm-load").onclick = async ()=>{
  const name = $("#mm-list").value; if(!name) return;
  const r = await jpost("/api/map_load", {name});
  if(!r.ok) alert("Load: " + (r.error || "failed"));
};
$("#mm-del").onclick = async ()=>{
  const name = $("#mm-list").value; if(!name) return;
  if(!confirm("Delete map '" + name + "'?")) return;
  await jpost("/api/map_delete", {name}); refreshMaps();
};
$("#mm-explore").onclick = ()=>{ exploring = !exploring; post({explore: exploring}); };
refreshMaps();

// map click / drag -> world coords
const mapC=$("#map"), mx=mapC.getContext("2d");
function toWorld(ev){ const r=mapC.getBoundingClientRect();
  const px=(ev.clientX-r.left)/r.width, py=(ev.clientY-r.top)/r.height;
  return [EXT[0]+px*(EXT[1]-EXT[0]), EXT[3]-py*(EXT[3]-EXT[2])]; }
let dragStart=null;
mapC.addEventListener("mousedown", ev=>{ dragStart=toWorld(ev); });
mapC.addEventListener("mouseup", ev=>{
  if(!dragStart) return; const w=toWorld(ev); const a=dragStart; dragStart=null;
  if(tool==="waypoint"){
    const inspect = ev.shiftKey;
    jpost("/api/waypoints",{op:"add", x:w[0], y:w[1], inspect});
  } else if(tool==="zone"){
    jpost("/api/zones",{op:"add", x0:Math.min(a[0],w[0]), x1:Math.max(a[0],w[0]),
                        y0:Math.min(a[1],w[1]), y1:Math.max(a[1],w[1])});
  }
});

// ---------------- rendering: world<->canvas ----------------
function W2C(c,x,y){ return [ (x-EXT[0])/(EXT[1]-EXT[0])*c.width, (EXT[3]-y)/(EXT[3]-EXT[2])*c.height ]; }

let MAP=null;
async function pollMap(){ try{ MAP=await (await fetch(API+"/api/map")).json(); }catch(e){} }
function drawMap(){
  const c=mapC, g=mx; g.clearRect(0,0,c.width,c.height);
  // occupancy grid image (if ready)
  if(MAP && MAP.ready && MAP.grid){
    const im=new Image(); im.onload=()=>g.drawImage(im,0,0,c.width,c.height);
    im.src="data:image/png;base64,"+MAP.grid;
  } else { g.fillStyle="#0a0e14"; g.fillRect(0,0,c.width,c.height); }
  // grid lines
  g.strokeStyle="#1b2434"; g.lineWidth=1;
  for(let xw=Math.ceil(EXT[0]); xw<=EXT[1]; xw++){ const p=W2C(c,xw,0); g.beginPath(); g.moveTo(p[0],0); g.lineTo(p[0],c.height); g.stroke(); }
  for(let yw=Math.ceil(EXT[2]); yw<=EXT[3]; yw++){ const p=W2C(c,0,yw); g.beginPath(); g.moveTo(0,p[1]); g.lineTo(c.width,p[1]); g.stroke(); }
  // no-go zones
  (MAP&&MAP.zones||[]).forEach(z=>{ const a=W2C(c,z[0],z[3]), b=W2C(c,z[1],z[2]);
    g.fillStyle="#ff4d4f22"; g.strokeStyle="#ff4d4f"; g.setLineDash([5,3]);
    g.fillRect(a[0],a[1],b[0]-a[0],b[1]-a[1]); g.strokeRect(a[0],a[1],b[0]-a[0],b[1]-a[1]); g.setLineDash([]); });
  // home
  const hp=W2C(c,0,0); g.fillStyle="#39d35333"; g.strokeStyle="#39d353";
  g.beginPath(); g.arc(hp[0],hp[1],10,0,7); g.fill(); g.stroke();
  g.fillStyle="#39d353"; g.font="10px sans-serif"; g.fillText("HOME",hp[0]+8,hp[1]-8);
  // planned path
  if(MAP&&MAP.path&&MAP.path.length){ g.strokeStyle="#3fb6ff"; g.lineWidth=2; g.beginPath();
    MAP.path.forEach((p,i)=>{ const q=W2C(c,p[0],p[1]); i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]); }); g.stroke(); }
  // trajectory
  if(MAP&&MAP.trail&&MAP.trail.length){ g.strokeStyle="#5b6b82"; g.lineWidth=1.5; g.beginPath();
    MAP.trail.forEach((p,i)=>{ const q=W2C(c,p[0],p[1]); i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]); }); g.stroke(); }
  // moving obstacles
  (MAP&&MAP.movers||[]).forEach(m=>{ const q=W2C(c,m[0],m[1]); g.fillStyle="#ff9800";
    g.beginPath(); g.arc(q[0],q[1],6,0,7); g.fill(); });
  // leader
  if(MAP&&MAP.leader){ const q=W2C(c,MAP.leader[0],MAP.leader[1]); g.fillStyle="#2b8fd6";
    g.fillRect(q[0]-5,q[1]-5,10,10); }
  // waypoints
  (MAP&&MAP.waypoints||[]).forEach((w,i)=>{ const q=W2C(c,w.x,w.y);
    g.fillStyle=w.done?"#5b6b82":(w.inspect?"#ffb020":"#3fb6ff");
    g.beginPath(); g.arc(q[0],q[1],9,0,7); g.fill();
    g.fillStyle="#04121f"; g.font="bold 11px sans-serif"; g.textAlign="center"; g.textBaseline="middle";
    g.fillText((i+1),q[0],q[1]); g.textAlign="start"; g.textBaseline="alphabetic";
    if(w.inspect){ g.fillStyle="#ffb020"; g.fillText("🔍",q[0]+9,q[1]-9);} });
  // robot pose + heading
  if(S.x!==undefined){ const q=W2C(c,S.x,S.y); const yaw=(S.yaw||0)*Math.PI/180;
    g.save(); g.translate(q[0],q[1]); g.rotate(-yaw);
    g.fillStyle=S.fallen?"#ff4d4f":"#e6edf3"; g.beginPath();
    g.moveTo(11,0); g.lineTo(-7,-7); g.lineTo(-7,7); g.closePath(); g.fill(); g.restore();
    // warning radius
    if(S.proximity_warn){ g.strokeStyle="#ff4d4f88"; const rr=CFG.avoidance.warning_radius/(EXT[1]-EXT[0])*c.width;
      g.beginPath(); g.arc(q[0],q[1],rr,0,7); g.stroke(); }
  }
}

// ---------------- lidar panel ----------------
const lidC=$("#lidar"), lx=lidC.getContext("2d");
let SCAN=null;
async function pollLidar(){ try{ SCAN=await (await fetch(API+"/api/lidar")).json(); }catch(e){} }
function drawLidar(){
  const c=lidC, g=lx, cx=c.width/2, cy=c.height/2; g.clearRect(0,0,c.width,c.height);
  g.fillStyle="#0a0e14"; g.fillRect(0,0,c.width,c.height);
  const rmax=(SCAN&&SCAN.range_max)||5, scl=(Math.min(cx,cy)*0.92)/rmax;
  g.strokeStyle="#1b2434";
  [1,2,3,4,5].forEach(r=>{ if(r<=rmax){ g.beginPath(); g.arc(cx,cy,r*scl,0,7); g.stroke(); }});
  // warning ring
  g.strokeStyle="#f5a62366"; g.beginPath(); g.arc(cx,cy,CFG.avoidance.warning_radius*scl,0,7); g.stroke();
  (SCAN&&SCAN.points||[]).forEach(p=>{ const px=cx+p[1]*scl*-1, py=cy-p[0]*scl; // body x up, y left->left
    g.fillStyle="#39d353"; g.beginPath(); g.arc(px,py,2.5,0,7); g.fill(); });
  // robot
  g.fillStyle="#3fb6ff"; g.beginPath(); g.moveTo(cx,cy-8); g.lineTo(cx-6,cy+6); g.lineTo(cx+6,cy+6); g.closePath(); g.fill();
}

// ---------------- telemetry + log ----------------
function cls(v,warn,bad){ return v>=bad?"bad":v>=warn?"warn":""; }
function telem(){
  const t=$("#telemetry");
  const rows=[
    ["State", (S.estop?"E-STOP":(S.fallen?"FALLEN":(S.auto_status||S.mode||"-"))).toUpperCase(),
      S.estop||S.fallen?"bad":""],
    ["Gait", S.gait||"-", ""],
    ["Pos", (S.x??0).toFixed(2)+", "+(S.y??0).toFixed(2), ""],
    ["Heading", (S.yaw??0).toFixed(0)+"°", ""],
    ["Tilt", (S.tilt??0).toFixed(1)+"°", cls(S.tilt||0,15,35)],
    ["Height", ((S.height??0)*1000).toFixed(0)+" mm", ""],
    ["Cmd vel", (S.speed_cmd??0).toFixed(2)+" m/s", ""],
    ["Act vel", (S.speed_act??0).toFixed(2)+" m/s", ""],
    ["Proximity", (S.min_range??9).toFixed(2)+" m", S.proximity_warn?"warn":""],
    ["Mission", S.mission_progress||"—", ""],
  ];
  t.innerHTML = rows.map(r=>`<div class="k">${r[0]}</div><div class="v ${r[2]}">${r[1]}</div>`).join("");
  // battery
  const b=S.battery??100; $("#batt-fill").style.width=b+"%";
  $("#batt-fill").style.background = b<20?"linear-gradient(90deg,#c92a2a,#ff4d4f)":b<50?"linear-gradient(90deg,#e8a13a,#f5c542)":"linear-gradient(90deg,#2f9e44,#39d353)";
  $("#batt-txt").textContent = b.toFixed(0)+"%  ·  "+(S.watts??0).toFixed(0)+" W";
  // top-control states
  $("#btn-power").classList.toggle("on", !!S.power);
  $("#btn-power").textContent = S.power?"⏻ POWERED":"⏻ POWER";
  $("#btn-estop").classList.toggle("on", !!S.estop);
  document.querySelectorAll(".mode").forEach(m=> m.classList.toggle("active", m.dataset.mode===S.mode ||
    (m.dataset.mode==="stand" && S.posture==="stand" && S.mode==="idle")));
  document.querySelectorAll("[data-gait]").forEach(g=> g.classList.toggle("active", g.dataset.gait===S.gait));
  // joysticks: grey + inert outside manual driving / off / e-stopped; e-stop
  // also force-releases any knob held mid-drag
  const active = sticksActive();
  $("#joysticks").classList.toggle("disabled", !active);
  if(!active && (joy.L.held || joy.R.held)) releaseAll();
  // map manager: mode, coverage, explore toggle, localization source
  const nav = S.launch_mode === "navigation";
  $("#mm-mode").textContent = (S.launch_mode||"").toUpperCase();
  const em = $("#mm-explore"), ex = !!S.exploring;
  em.classList.toggle("on", ex); em.textContent = ex ? "⏹ Stop Explore" : "🧭 Explore & Map";
  exploring = ex;
  em.style.display = nav ? "none" : "";
  $("#mm-cover").style.display = nav ? "none" : "";
  $("#mm-cover").textContent = "coverage " + Math.round((S.coverage||0)*100) + "%";
  $("#mm-loc").textContent = nav ? ("loc: " + (S.loc_source||"ground_truth")) : "";
  // proximity indicator + camera badge
  $("#prox").classList.toggle("warn", !!S.proximity_warn);
  const badge=$("#cam-badge");
  badge.innerHTML = (arucoOn && S.markers && S.markers.length)?
     S.markers.map(m=>`<span class="tag">ID ${m}</span>`).join("")+"<span class='muted'>marker</span>":"";
}
async function pollLog(){
  try{ const ev=await (await fetch(API+"/api/events")).json();
    $("#log").innerHTML = ev.slice(-40).map(e=>
      `<div class="e ${e.type}"><span class="t">${e.wall}</span> ${e.message}</div>`).join(""); }catch(e){}
}

// ---------------- loops ----------------
async function pollState(){
  try{ S=await (await fetch(API+"/api/state")).json(); setConn(true); }
  catch(e){ setConn(false); }
  telem();
}
// connection banner — only affects a page that has a #conn element / .offline CSS
// (the remote console). The local same-origin page has neither, so this is a no-op.
function setConn(ok){
  document.body.classList.toggle("offline", !ok);
  const el = document.getElementById("conn");
  if(el){ el.textContent = ok ? "● connected" : "● OFFLINE — start the robot: ros2 launch quadruped_bringup system.launch.py";
          el.className = "conn " + (ok ? "on" : "off"); }
}
setInterval(pollState, 1000/CFG.gui.state_rate_hz);
setInterval(()=>{ pollLidar(); }, 120);
setInterval(()=>{ pollMap(); }, 250);
setInterval(pollLog, 700);
function raf(){ drawMap(); drawLidar(); requestAnimationFrame(raf); }
raf();
