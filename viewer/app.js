"use strict";
const $ = id => document.getElementById(id);
const runs = JSON.parse($("data").textContent);
$("data").remove();
const titles = {collision:"Two-soliton collision", single:"Single soliton", gaussian:"Gaussian pulse"};
const compact = (x, p=5) => String(Number(x.toPrecision(p)));
const scientific = x => x === 0 ? "0" : x.toExponential(3);
let run, n, index = 0, frameCount, field, reference, heatmap;
let playing = false, clock = 0, remainder = 0, probe = null;
let profileArea, mapArea;

// Load only the active experiment into typed arrays.
function decode(encoded) {
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  if (new Uint8Array(new Uint16Array([1]).buffer)[0] === 1) return new Float64Array(bytes.buffer);
  const view = new DataView(bytes.buffer);
  return Float64Array.from({length:bytes.length/8}, (_, i) => view.getFloat64(8*i, true));
}

function select(experiment) {
  index = 0;
  pause();
  probe = null;
  run = experiment;
  const cfg = run.config;
  n = cfg.points;
  frameCount = cfg.frames;
  field = decode(run.u);
  reference = run.reference ? decode(run.reference) : null;
  $("scrub").max = frameCount-1;
  $("duration").textContent = "/ "+cfg.duration;
  $("compare").hidden = !reference;
  $("exact").checked = $("initial").checked = false;
  $("errLabel").textContent = reference ? "Max |u − exact|" : "Minimum amplitude";
  $("parameters").textContent = n+" grid points · Period "+cfg.length+
    " · Time step "+compact(run.step,7)+" · "+frameCount+" frames · Fourier method with integrating factor RK4";
  $("summary").textContent = {
    single:"A solitary wave travels at speed "+cfg.speed+" with theoretical height "+compact(cfg.speed/2)+".",
    collision:"The faster pulse overtakes the slower one. Their speeds are "+cfg.fast+" and "+cfg.slow+".",
    gaussian:"The initial Gaussian has height "+cfg.amplitude+" and standard deviation "+cfg.width+". No exact comparison is available."
  }[run.case];
  for (const button of $("experiments").children) {
    button.setAttribute("aria-pressed",button.dataset.case === run.case);
  }
  heatmap = makeMap();
  render();
}

function makeMap() {
  const buffer = document.createElement("canvas");
  buffer.width = n;
  buffer.height = frameCount;
  const context = buffer.getContext("2d");
  const pixels = context.createImageData(n,frameCount);
  const stops = [[22,34,60],[48,75,166],[20,141,170],[81,234,197],[255,227,167]];
  const span = run.max - run.min || 1;
  for (let j=0; j<field.length; j++) {
    const f = Math.max(0,Math.min(4,(field[j]-run.min)*4/span));
    const k = Math.min(Math.floor(f),3);
    for (let c=0; c<3; c++) pixels.data[4*j+c] = stops[k][c] + (stops[k+1][c]-stops[k][c])*(f-k);
    pixels.data[4*j+3] = 255;
  }
  context.putImageData(pixels,0,0);
  return buffer;
}

function setup(id) {
  const canvas = $(id);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio || 1, 3);
  const width = Math.round(w*ratio), height = Math.round(h*ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.fillStyle = "#101925";
  ctx.fillRect(0,0,w,h);
  ctx.font = "12px Consolas, monospace";
  ctx.fillStyle = "#9caec5";
  const left = w<450 ? 43 : 55, right = w-20, bottom = h-28, top = 14;
  const X = fraction => left+(right-left)*fraction;
  ctx.textAlign = "center";
  const ticks = w < 470 ? 4 : 10;
  for (let i=0; i<=ticks; i++) {
    const x = X(i/ticks);
    ctx.fillText(compact(run.config.length*i/ticks,4),x,bottom+20);
    if (id === "profile") segment(ctx,x,top,x,bottom,"#223048");
  }
  ctx.textAlign = "right";
  return {ctx, w, h, left, right, top, bottom, X};
}

function segment(ctx, x1, y1, x2, y2, color, width=1) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.moveTo(x1,y1);
  ctx.lineTo(x2,y2);
  ctx.stroke();
}

function drawProfile() {
  profileArea = setup("profile");
  const {ctx, left, right, top, bottom, X, w} = profileArea;
  const height = run.max - Math.min(0,run.min) || 1;
  const low = Math.min(0,run.min) - 0.04*height, high = run.max + 0.09*height;
  const Y = v => bottom - (v-low)*(bottom-top)/(high-low);
  const raw = (high-low)/6;
  const unit = 10**Math.floor(Math.log10(raw));
  const step = [1,2,2.5,5,10].find(v => v*unit >= raw)*unit;
  for (let k=Math.ceil(low/step); k*step<=high; k++) {
    const y = Y(k*step);
    segment(ctx,left,y,right,y,k === 0 ? "#45556e" : "#263449");
    ctx.fillText(compact(k*step,3),left-10,y+4);
  }
  function trace(data, offset, color, dash, weight, shade=false) {
    ctx.beginPath();
    ctx.moveTo(left,Y(data[offset]));
    for (let i=1; i<n; i++) ctx.lineTo(X(i/n),Y(data[offset+i]));
    ctx.lineTo(right,Y(data[offset]));
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
    if (shade) {
      const fill = ctx.createLinearGradient(0,top,0,bottom);
      fill.addColorStop(0,"#60ebc850");
      fill.addColorStop(1,"#60ebc805");
      ctx.lineTo(right,Y(0));
      ctx.lineTo(left,Y(0));
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    }
  }
  if ($("initial").checked) trace(field,0,"#b3a2ff",[4,5],1.8);
  trace(field,index*n,"#60ebc8",[],2.7,true);
  if (reference && $("exact").checked) trace(reference,index*n,"#ffc27d",[7,6],2);
  $("probe").hidden = probe === null;
  if (probe !== null) {
    const x = X(probe/n), value = field[index*n+probe];
    segment(ctx,x,top,x,bottom,"#adbcd7");
    ctx.fillStyle = "#ecfffa";
    ctx.beginPath();
    ctx.arc(x,Y(value),4,0,2*Math.PI);
    ctx.fill();
    $("probe").textContent = "x "+compact(probe*run.config.length/n)+"  ·  u "+compact(value);
    $("probe").style.left = Math.max(0, Math.min(x+10,w-$("probe").offsetWidth))+"px";
  }
}

function drawMap() {
  mapArea = setup("map");
  const {ctx, left, right, top, bottom} = mapArea;
  ctx.drawImage(heatmap,left,top,right-left,bottom-top);
  for (let j=0; j<=4; j++) {
    const y = top+(bottom-top)*j/4;
    ctx.fillText(compact(run.config.duration*j/4,3),left-10,y+4);
  }
  const y = top+(bottom-top)*index/(frameCount-1);
  segment(ctx,left,y,right,y,"#ffffffdc",1.5);
}

function render() {
  const row = field.subarray(index*n,(index+1)*n);
  $("time").textContent = compact(run.times[index],7);
  $("scrub").value = index;
  $("scrub").setAttribute("aria-valuetext","Time "+$("time").textContent);
  $("frame").textContent = "Frame "+(index+1)+" / "+frameCount;
  $("back").disabled = index === 0;
  $("next").disabled = index === frameCount-1;
  $("peak").textContent = compact(Math.max(...row),7);
  $("mass").textContent = compact(run.mass[index],8);
  $("drift").textContent = scientific(run.norm[index]/run.norm[0] - 1);
  $("error").textContent = run.error ? scientific(run.error[index]) : compact(Math.min(...row),5);
  drawProfile();
  drawMap();
}

function pause() {
  playing = false;
  $("play").textContent = index === frameCount-1 ? "Replay" : "Play";
}
function seek(target) {
  index = Math.max(0,Math.min(frameCount-1,Math.round(target)));
  pause();
  render();
}
let animation;
function advance(now) {
  if (!playing) return;
  const frames = (now-clock)*0.02*Number($("rate").value) + remainder;
  clock = now;
  remainder = frames % 1;
  if (frames >= 1) {
    index = Math.min(frameCount-1,index+Math.floor(frames));
    render();
    if (index === frameCount-1) return pause();
  }
  animation = requestAnimationFrame(advance);
}
function toggle() {
  if (playing) return pause();
  if (index === frameCount-1) seek(0);
  playing = true;
  $("play").textContent = "Pause";
  clock = performance.now();
  remainder = 0;
  cancelAnimationFrame(animation);
  animation = requestAnimationFrame(advance);
}

$("play").onclick = toggle;
$("back").onclick = () => seek(index-1);
$("next").onclick = () => seek(index+1);
$("scrub").oninput = e => seek(e.target.valueAsNumber);
$("initial").onchange = $("exact").onchange = drawProfile;
$("profile").onpointermove = e => {
  const {left,right} = profileArea;
  const sample = Math.round(n*(e.offsetX-left)/(right-left));
  probe = sample < 0 || sample > n ? null : sample % n;
  drawProfile();
};
$("profile").onpointerleave = () => { probe = null; drawProfile(); };
function scrubMap(e) {
  const {top,bottom} = mapArea;
  seek((frameCount-1)*(e.offsetY-top)/(bottom-top));
}
$("map").onpointerdown = e => {
  $("map").setPointerCapture(e.pointerId);
  scrubMap(e);
};
$("map").onpointermove = e => { if ($("map").hasPointerCapture(e.pointerId)) scrubMap(e); };
document.addEventListener("keydown",e => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches("input,select,textarea")) return;
  if (e.code === "Space" && e.target.matches("button,summary")) return;
  const commands = {Space:toggle, ArrowLeft:()=>seek(index-1), ArrowRight:()=>seek(index+1),
    Home:()=>seek(0), End:()=>seek(frameCount-1)};
  if (Object.hasOwn(commands,e.code)) { e.preventDefault(); commands[e.code](); }
});
function save(blob, ext, name) {
  const a = document.createElement("a");
  a.download = name+"."+ext;
  a.href = URL.createObjectURL(blob);
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
$("png").onclick = () => {
  const name = run.case+"-"+index;
  const source = $("profile");
  const image = document.createElement("canvas");
  const scale = source.width/source.clientWidth;
  const w = source.clientWidth, h = source.clientHeight;
  image.width = Math.round((w+40)*scale);
  image.height = Math.round((h+95)*scale);
  const ctx = image.getContext("2d");
  ctx.scale(scale,scale);
  ctx.fillStyle = "#101925";
  ctx.fillRect(0,0,w+40,h+95);
  ctx.drawImage(source,28,52,w,h);
  ctx.fillStyle = "#edf5fc";
  ctx.font = "bold 15px sans-serif";
  ctx.fillText(titles[run.case]+"   ·   t = "+compact(run.times[index],7),16,22);
  ctx.font = "12px sans-serif";
  const lines = [["Solution","#60ebc8"]];
  if ($("initial").checked) lines.push(["Initial","#b3a2ff"]);
  if (reference && $("exact").checked) lines.push(["Exact","#ffc27d"]);
  lines.forEach(([label,color],i) => {
    ctx.fillStyle = color;
    ctx.fillText(label,16+80*i,42);
  });
  ctx.fillStyle = "#c4d2e5";
  ctx.textAlign = "center";
  ctx.fillText("Position x",28+w/2,h+78);
  ctx.rotate(-Math.PI/2);
  ctx.fillText("Amplitude u",-(52+h/2),20);
  image.toBlob(blob=>save(blob,"png",name));
};
$("csv").onclick = () => {
  const rows = ["t,x,u,reference,absolute_error"];
  for (let j=0; j<n; j++) {
    const y = field[index*n+j], exact = reference?.[index*n+j];
    rows.push([run.times[index],j*(run.config.length/n),y,exact,reference ? Math.abs(y-exact) : ""].join(","));
  }
  save(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}),"csv",run.case+"-"+index);
};
for (const experiment of runs) {
  const button = document.createElement("button");
  button.textContent = titles[experiment.case];
  button.dataset.case = experiment.case;
  button.onclick = () => select(experiment);
  $("experiments").append(button);
}
select(runs[0]);
new ResizeObserver(render).observe($("profile"));
new ResizeObserver(drawMap).observe($("map"));
