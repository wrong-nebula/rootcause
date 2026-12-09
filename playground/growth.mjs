import { RootcauseWorkerClient } from "../pkg/rootcause-worker.mjs";

const $ = id => document.getElementById(id);
const canvas = $("model");
const ctx = canvas.getContext("2d");
const latin = { european_larch: "Larix decidua", southern_magnolia: "Magnolia grandiflora", live_oak: "Quercus virginiana", american_elm: "Ulmus americana", norway_spruce: "Picea abies", european_beech: "Fagus sylvatica", silver_birch: "Betula pendula", japanese_maple: "Acer palmatum" };
const drivers = {
  torque: ["#af6224", "Bending torque"],
  child_support: ["#256b61", "Child support"],
  buckling: ["#7362a3", "Buckling resistance"],
  retained: ["#687982", "Retained wood"],
  initial: ["#8c8172", "Initial shoot"]
};
const momentKey = [["#607780", "Low bending moment"], ["#bc7d23", "High bending moment"]];
const keys = {
  tree: [["#607849", "Foliage at surviving tips"]],
  light: [["#8a69a6", "Shade in 12.5 cm voxels"], ["#ad7514", "Open light at up to five tips"]],
  energy: [["#b37a1f", "Collected light to trunk"], ["#378359", "Growth energy to tips"], ["#b54d37", "Pruned this year"]],
  load: Object.values(drivers)
};
const client = await RootcauseWorkerClient.create().catch(e => { $("status").textContent = e.message; throw e; });
const catalog = (await client.inspect(null, "species")).profiles;
const profiles = new Map(catalog.map(profile => [profile.slug, profile]));
const existing = Array.from($("species").options, option => ({
  slug: option.value, common: option.text, latin: latin[option.value]
}));
const allSpecies = [...existing, ...catalog].sort((a,b) => a.common.localeCompare(b.common));
function filterSpecies() {
  const selected = $("species").value || "european_beech";
  const query = $("species-search").value.trim().toLocaleLowerCase();
  const matches = allSpecies.filter(p => (p.common+" "+p.latin+" "+p.slug).toLocaleLowerCase().includes(query));
  const options = matches.map(p => new Option(p.common, p.slug));
  if (!matches.some(p => p.slug === selected)) {
    const current = allSpecies.find(p => p.slug === selected);
    options.unshift(new Option(current.common, selected));
  }
  $("species").replaceChildren(...options);
  $("species").value = selected;
  $("match-count").textContent = query ? (matches.length ? matches.length+" matching "+(matches.length === 1 ? "tree" : "trees") : "No matches") : "";
  return matches;
}
filterSpecies();
const requested = new URLSearchParams(location.search).get("species");
if (requested && allSpecies.some(p => p.slug === requested)) $("species").value = requested;
let view = location.hash === "#load" ? "load" : "tree", yaw = -0.65, frame, mature, extent = 1, year = 60;
let playing = false, phase = 0, generation = 0, request = 0, ready = false;
let playId = 0, timer, passStart = 0;
const cache = new Map();
let selectedJoint = 0, hitSegments = [], dragStart = null, dragged = false;
function momentView() { return $("load-color").value === "moment"; }

function isEvergreen(species) {
  return profiles.get(species)?.evergreen ?? ["southern_magnolia", "live_oak", "norway_spruce"].includes(species);
}

function showsFoliage() {
  return $("foliage").checked && ($("season").value !== "winter" || isEvergreen($("species").value));
}

function legend() {
  $("key").replaceChildren();
  $("load-mode").hidden = view !== "load";
  $("joint-panel").hidden = view !== "load";
  const palette = view === "tree" && !showsFoliage() ? [] : view === "load" && momentView() ? momentKey : keys[view];
  for (const [color, label] of palette) {
    const row = document.createElement("p"), dot = document.createElement("span");
    dot.className = "dot"; dot.style.background = color; row.append(dot, label); $("key").append(row);
  }
  if (view === "light" || view === "load") {
    const text = document.createElement("p");
    text.textContent = view === "light" ? "Gravity sag paused." : "Gravity and 30 m/s wind drag.";
    $("key").append(text);
  }
  $("play").textContent = playing ? "Pause" : view === "energy" ? "Play 3 annual cycles" : "Play growth";
}

function stop() {
  playId++; playing = false; clearTimeout(timer); legend();
}

async function selectYear(value) {
  const id = ++request;
  const data = cache.get(value) ?? (await client.inspect("specimen", "growth/" + value)).frame;
  if (id !== request) return;
  // Retain a few adjacent years for replay without duplicating the entire WASM history.
  if (!cache.has(value) && cache.size >= 4) cache.delete(cache.keys().next().value);
  if (year !== value) selectedJoint = 0; // Pruning can renumber joints between frames.
  cache.set(value, data); year = value; frame = data;
  $("year").value = value; $("age").textContent = value + (value === 1 ? " year" : " years");
  draw();
}

// The worker exports the same masked foliage texture used by the GLB. Tint
// in linear light, then cache the nine small canvases for rotation and replay.
let leafCards = [];
// Group the selected year's reconstructed lateral sprays with their woody hosts.
const extensionsByFrame = new WeakMap();
function extensionsByHost(frame) {
  if (!frame.beech_extensions) return;
  if (extensionsByFrame.has(frame)) return extensionsByFrame.get(frame);
  const groups = new Map();
  for (const [host, base, shoot] of frame.beech_extensions) {
    if (!groups.has(host)) groups.set(host, []);
    groups.get(host).push([base, shoot]);
  }
  extensionsByFrame.set(frame, groups);
  return groups;
}
async function prepareLeafCards(bytes, palette) {
  const bitmap = await createImageBitmap(new Blob([bytes], {type:"image/png"}));
  const makeCanvas = () => Object.assign(document.createElement("canvas"), {width:bitmap.width, height:bitmap.height});
  const original = makeCanvas().getContext("2d");
  original.drawImage(bitmap, 0, 0);
  const source = original.getImageData(0,0,bitmap.width,bitmap.height);
  const linear = value => value <= .04045 ? value / 12.92 : ((value+.055)/1.055)**2.4;
  const srgb = value => value <= .0031308 ? value*12.92 : 1.055*value**(1/2.4)-.055;
  const cards = palette.map(rgb => {
    const canvas = makeCanvas(), paint = canvas.getContext("2d");
    const out = paint.createImageData(bitmap.width,bitmap.height);
    const tables = rgb.map(factor => Uint8ClampedArray.from({length:256}, (_,i) => 255*srgb(linear(i/255)*factor)));
    for (let i=0;i<out.data.length;i+=4) {
      for (let channel=0;channel<3;channel++) out.data[i+channel] = tables[channel][source.data[i+channel]];
      out.data[i+3] = source.data[i+3] < 107 ? 0 : source.data[i+3];
    }
    paint.putImageData(out,0,0);
    return canvas;
  });
  bitmap.close();
  return cards;
}

async function run() {
  if (!$("seed").reportValidity() || $("seed").value === "") return;
  const id = ++generation; ++request; stop(); ready = false; frame = null; mature = null; cache.clear();
  selectedJoint = 0; hitSegments = []; leafCards = []; $("leaf-source").hidden = true;
  $("joint-driver").textContent = ""; $("joint-values").replaceChildren();
  $("year").disabled = $("play").disabled = true;
  $("specimen").textContent = $("species").selectedOptions[0].textContent;
  const profile = profiles.get($("species").value);
  $("latin").textContent = profile?.latin ?? latin[$("species").value];
  $("account").hidden = !profile;
  if (profile) {
    $("evidence").textContent = profile.evidence;
    $("dimensions").textContent = "Representative mature size · "+profile.height_m+" m tall"+(profile.spread_m ? " × "+profile.spread_m+" m wide" : "");
    $("source").href = profile.source;
    $("study").hidden = !profile.study;
    if (profile.study) $("study").href = profile.study;
  }
  $("status").textContent = "Growing specimen…"; $("measures").textContent = ""; draw();
  try {
    await client.reset();
    if (id !== generation) return;
    await client.eval(`specimen = grow_tree("${$("species").value}", seed=${Number($("seed").value)}, years=60, season="${$("season").value}", record=true, sag=${view !== "light"})`);
    if (id !== generation) return;
    const result = await client.inspect("specimen", "growth");
    if (id !== generation) return;
    const appearance = await client.inspect("specimen", "foliage");
    if (id !== generation) return;
    if (appearance.reference?.page) {
      $("leaf-source").href = appearance.reference.page;
      $("leaf-source").hidden = false;
    }
    if (appearance.has_texture) {
      const bytes = await client.exportBytes("specimen","foliage_png");
      if (id !== generation) return;
      const cards = await prepareLeafCards(bytes, appearance.palette);
      if (id !== generation) return;
      leafCards = cards;
    }
    mature = result.frame; cache.set(60, mature);
    extent = mature.branches.reduce((h, r) => Math.max(h, r[3]), 1);
    await selectYear(year);
    if (id !== generation) return;
    ready = true; $("status").textContent = "";
    $("year").disabled = $("play").disabled = false;
  } catch (e) { if (id === generation) $("status").textContent = e.message; }
}

function line(a, b, color, width) {
  ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke();
}

let displayedLoad;
function showJoint(rows) {
  const i = selectedJoint, load = frame.loads[i];
  if (displayedLoad === load) return;
  displayedLoad = load;
  $("joint").max = rows.length - 1;
  $("joint").value = i;
  const last = load.driver === "retained"
    ? ` · set by ${drivers[load.set_by][1].toLowerCase()} in year ${load.set_year}` : "";
  $("joint-driver").textContent = (i === 0 ? "Trunk base · " : "") + drivers[load.driver][1] + last;
  const cm = meters => (meters * 100).toFixed(2) + " cm";
  const moment = value => Math.round(value).toLocaleString() + " N·m";
  const values = [
    ["Wood radius", cm(rows[i][4])], ["Torque radius", cm(load.torque_radius_m)],
    ["Child support", cm(load.support_radius_m)], ["Buckling radius", cm(load.buckling_radius_m)],
    ["Wind moment", moment(load.wind_moment_nm)], ["Gravity moment", moment(load.gravity_moment_nm)],
    ["Combined moment", moment(rows[i][8])]
  ];
  const list = document.createDocumentFragment();
  for (const [label, value] of values) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label; dd.textContent = value; list.append(dt, dd);
  }
  $("joint-values").replaceChildren(list);
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,w,h);
  if (!frame || !mature) return;
  const cos = Math.cos(yaw), sin = Math.sin(yaw);
  const horizontal = (x,y) => x*cos - y*sin;
  const vertical = (x,y,z) => z*0.99 - (x*sin + y*cos)*0.14;
  let left = 0, right = 0, top = 0, bottom = 0;
  for (const [,x,y,z] of mature.branches) {
    const u = horizontal(x,y), v = vertical(x,y,z);
    left = Math.min(left,u); right = Math.max(right,u); top = Math.max(top,v); bottom = Math.min(bottom,v);
  }
  const scale = Math.min(w*0.85 / (right-left+0.8), (h-150) / (top-bottom+0.8));
  const ox = w*0.5 - (left+right)*scale*0.5, oy = h-54 + bottom*scale;
  const project = ([x,y,z]) => [ox+horizontal(x,y)*scale, oy-vertical(x,y,z)*scale];
  const root = project([0,0,0]);
  line([w*.06,oy],[w*.94,oy],"#ccd0c1",1);
  const meterStep = extent > 12 ? 5 : 2;
  ctx.fillStyle = "#6b7668"; ctx.font = "10px ui-monospace, monospace";
  for (let m = 0; m <= extent; m += meterStep) {
    const y = oy-m*scale*.99;
    line([w*.05,y],[w*.05+5,y],"#aab3a3",1); ctx.fillText(m+" m",w*.05+9,y+3);
  }
  const rows = frame.branches;
  hitSegments = [];
  const points = rows.map(r => project(r.slice(1,4)));
  const showLeaves = showsFoliage() && view === "tree";
  const extensions = showLeaves ? extensionsByHost(frame) : undefined;
  let height = 0, tips = 0;
  const progress = playing ? Math.min(1, (performance.now()-passStart)/620) : 1;
  const pulseYear = (phase === 0 ? 1-progress : progress) * year;
  ctx.save(); ctx.beginPath(); ctx.rect(0,0,w,oy+1); ctx.clip();
  ctx.lineCap = "round";
  for (let i=0; i<rows.length; i++) {
    const [parent,,,,radius,born,light,energy,torque,tip] = rows[i];
    const a = parent < 0 ? root : points[parent], b = points[i];
    let color = "#514c3e";
    let width = Math.max(0.6, radius*scale*1.85);
    if (view === "load") {
      hitSegments.push([a,b,width]);
      color = drivers[frame.loads[i].driver][0];
      if (momentView()) {
        const t = Math.min(1, Math.log1p(torque) / Math.log1p(Math.max(1,rows[0][8])));
        color = `rgb(${96+92*t} ${119+6*t} ${128-93*t})`;
      }
    } else if (view === "energy") {
      const upward = phase === 1;
      const flow = upward ? energy : light;
      const rootFlow = rows[0][upward ? 7 : 6];
      const share = Math.sqrt(flow / Math.max(rootFlow, 0.001));
      width = Math.max(.65, share * Math.min(16,scale*.5));
      const carrying = playing && Math.abs(born-pulseYear) < Math.max(1,year*.065);
      color = flow > 0 ? (upward ? "#548064" : "#a57836") : "#98a28b";
      if (carrying && flow > 0) color = upward ? "#65b96e" : "#efb342";
    } else if (view === "light") color = born === year ? "#517a50" : "#a9aa9a";
    ctx.lineCap = parent < 0 ? "butt" : "round";
    line(a,b,color,width);
    const card = leafCards[frame.foliage_tones[i]-1];
    const fan = frame.beech_fans?.[i];
    if (card && showLeaves && fan) {
      // Project the same shoot positions, directions and widths as the folded GLB cards.
      for (let j = 0; j < fan.count; j++) {
        const t = (j + 0.5) / fan.count;
        const angle = fan.phase + j * 2.3999631;
        const x = Math.cos(angle), y = Math.sin(angle);
        const lift = fan.lift + 0.48 * Math.sin(angle + fan.phase);
        const reach = fan.reach * (0.91 + 0.09 * x) * scale;
        const length = reach / Math.hypot(1, lift);
        const wide = reach * 0.85;
        ctx.save();
        ctx.transform(horizontal(y,-x)*wide, -vertical(y,-x,0)*wide,
          -horizontal(x,y)*length, vertical(x,y,lift)*length,
          a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t);
        ctx.drawImage(card, -0.5, -1, 1, 1);
        ctx.restore();
      }
    } else if (card && showLeaves) {
      const base = parent < 0 ? [0,0,0,0] : rows[parent];
      const size = scale*Math.min(.38, Math.max(.12, Math.hypot(rows[i][1]-base[1], rows[i][2]-base[2], rows[i][3]-base[3])));
      const heading = Math.atan2(b[1]-a[1], b[0]-a[0]);
      for (const [t,spread] of [[.35,-.85],[.65,.85],[1,0]]) {
        ctx.save();
        ctx.translate(a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t);
        ctx.rotate(heading+spread+Math.PI/2);
        ctx.drawImage(card,-size*.5,-size*1.1,size,size*1.1);
        ctx.restore();
      }
    }
    const laterals = extensions?.get(i);
    if (card && laterals) {
      for (const [base, shoot] of laterals) {
        const [x, y, z] = shoot;
        const xy = Math.hypot(x, y);
        if (xy < 1e-6) continue;
        const width = 0.85 * Math.hypot(x, y, z) * scale;
        const [px, py] = project(base);
        ctx.save();
        ctx.transform(horizontal(y/xy,-x/xy)*width, -vertical(y/xy,-x/xy,0)*width,
          -horizontal(x,y)*scale, vertical(x,y,z)*scale, px, py);
        ctx.drawImage(card, -0.5, -1, 1, 1);
        ctx.restore();
      }
    }
    height = Math.max(height, rows[i][3]); tips += tip;
  }
  ctx.restore();
  if (view === "load") {
    const [base] = hitSegments[selectedJoint];
    ctx.beginPath(); ctx.arc(...base, 5, 0, 2*Math.PI);
    ctx.strokeStyle = "#192d24"; ctx.lineWidth = 1.4; ctx.stroke();
    showJoint(rows);
  }
  if (view === "energy") {
    for (const [a,b] of frame.pruned) line(project(a),project(b),"#be4f36",2.4);
    ctx.fillStyle = phase === 1 ? "#296c47" : "#8b621e";
    ctx.fillText(phase === 1 ? "Routing energy to tips" : "Collecting light toward trunk",w*.05, h-32);
  }
  if (view === "light") {
    for (const probe of frame.probes) {
      for (const cell of probe.cells) {
        const [x,y] = project(cell), size = Math.max(1.5,scale*0.125);
        ctx.fillStyle = `rgba(116,79,157,${0.08 + Math.min(0.55,cell[3]*0.18)})`;
        ctx.fillRect(x-size/2,y-size/2,size,size);
      }
      const a = project(probe.origin);
      const b = project(probe.origin.map((v,j) => v + probe.direction[j]*Math.max(.6,extent*.035)));
      line(a,b,"#ad7514",2.3);
      const angle = Math.atan2(b[1]-a[1],b[0]-a[0]);
      for (const side of [-1,1]) line(b,[b[0]-6*Math.cos(angle+side*.55),b[1]-6*Math.sin(angle+side*.55)],"#ad7514",2);
    }
  }
  if (view === "light" && frame.probes.length && w >= 520) {
    drawProbe(frame.probes[0], Math.max(100,w-99), 89, cos, sin);
  }
  $("measures").textContent = height.toFixed(1)+" m · "+tips.toLocaleString()+(tips === 1 ? " live tip" : " live tips");
}

function drawProbe(probe, x, y, cos, sin) {
  // Magnify the actual 3 × 3 × 3 sample neighbourhood around one terminal.
  const center = probe.origin.map(v => (Math.floor(v/.125)+.5)*.125);
  const project = (dx,dy,dz) => [x+(dx*cos-dy*sin)*142,y+((dx*sin+dy*cos)*.36-dz*.93)*142];
  const depth = cell => cell[0]*sin+cell[1]*cos;
  const cells = [...probe.cells].sort((a,b) => depth(a)-depth(b));
  ctx.lineWidth = .6;
  for (const cell of cells) {
    const rel = cell.slice(0,3).map((v,j) => v-center[j]);
    const corners = Array.from({length:8}, (_,i) =>
      project(...rel.map((v,j) => v + ((i >> j) & 1 ? .0625 : -.0625))));
    ctx.strokeStyle = "rgba(99,74,128,.22)";
    for (const face of [[0,1,3,2],[0,1,5,4],[0,2,6,4]]) {
      ctx.beginPath();
      face.forEach((idx,j) => j ? ctx.lineTo(...corners[idx]) : ctx.moveTo(...corners[idx]));
      ctx.closePath(); ctx.fillStyle = `rgba(125,86,166,${.025+Math.min(.24,cell[3]*.09)})`; ctx.fill(); ctx.stroke();
    }
  }
  const end = project(...probe.direction.map(v=>v*.32));
  const angle = Math.atan2(end[1]-y,end[0]-x);
  line([x,y],end,"#ad7514",2.6);
  for (const side of [-1,1]) line(end,[end[0]-6*Math.cos(angle+side*.6),end[1]-6*Math.sin(angle+side*.6)],"#ad7514",2.5);
  ctx.fillStyle = "#596655"; ctx.font = "11px ui-monospace,monospace"; ctx.textAlign = "center";
  ctx.fillText("Tip sample · 12.5 cm",x,y+64); ctx.textAlign = "left";
}

async function play() {
  if (playing) { stop(); return; }
  if (!ready) return;
  const energy = view === "energy";
  const first = energy ? (year >= 58 ? 58 : Math.max(1, year+1)) : (year === 60 ? 0 : year);
  const last = energy ? first+2 : 60;
  playing = true; legend();
  const id = ++playId;
  async function tick(y, pass) {
    if (id !== playId) return;
    phase = pass;
    await selectYear(y);
    if (id !== playId) return;
    passStart = performance.now();
    if (energy) {
      const animate = () => {
        if (id !== playId || pass !== phase || year !== y) return;
        draw();
        if (performance.now() - passStart < 630) requestAnimationFrame(animate);
      };
      requestAnimationFrame(animate);
    }
    if (energy && pass === 0) timer = setTimeout(() => tick(y,1),650);
    else if (y < last) timer = setTimeout(() => tick(y+1,0),energy ? 650 : 220);
    else if (energy) timer = setTimeout(stop,650);
    else stop();
  }
  await tick(first,0);
}

$("play").onclick = play;
$("year").oninput = e => { stop(); phase = 0; selectYear(Number(e.target.value)); };
$("species-search").oninput = filterSpecies;
$("species-search").onkeydown = event => {
  if (event.key === "Enter") {
    const [first] = filterSpecies();
    if (first) { $("species").value = first.slug; run(); }
  }
  if (event.key === "ArrowDown") { event.preventDefault(); $("species").focus(); }
};
$("species").onchange = $("seed").onchange = $("season").onchange = run;
$("foliage").onchange = () => { legend(); draw(); };
for (const radio of document.querySelectorAll("input[name=view]")) {
  radio.onchange = () => {
    const old = view; view = radio.value; stop(); phase = 0;
    if ((old === "light") !== (view === "light")) run(); else draw();
  };
}
$("load-color").onchange = () => { legend(); draw(); };
$("joint").oninput = () => {
  const i = $("joint").valueAsNumber;
  if (frame && Number.isInteger(i) && i >= 0 && i < frame.branches.length) {
    selectedJoint = i; draw();
  }
};
canvas.onpointerdown = e => {
  dragStart = [e.clientX,e.clientY]; dragged = false; canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = e => {
  if (!dragStart || !canvas.hasPointerCapture(e.pointerId)) return;
  if (Math.hypot(e.clientX-dragStart[0],e.clientY-dragStart[1]) > 3) dragged = true;
  if (dragged) { yaw += e.movementX*.009; draw(); }
};
canvas.onpointercancel = () => { dragStart = null; };
canvas.onpointerup = e => {
  if (!dragStart) return;
  dragStart = null;
  if (view !== "load" || dragged || !frame) return;
  const rect = canvas.getBoundingClientRect(), x = e.clientX-rect.left, y = e.clientY-rect.top;
  let closest = Infinity;
  hitSegments.forEach(([[ax,ay],[bx,by],width], i) => {
    const dx = bx-ax, dy = by-ay;
    const t = Math.max(0,Math.min(1,((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy || 1)));
    const distance = Math.hypot(x-ax-t*dx,y-ay-t*dy);
    if (distance <= Math.max(9,width/2) && distance < closest) { closest = distance; selectedJoint = i; }
  });
  draw();
};
canvas.onkeydown = e => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault(); yaw += e.key === "ArrowLeft" ? -.15 : .15; draw();
  }
};
new ResizeObserver(draw).observe(canvas);
document.querySelector(`input[name=view][value="${view}"]`).checked = true;
legend(); run();
