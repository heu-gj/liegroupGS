"""Compare the five TRAIN initializations using their sealed point correspondences.

Run from 6dof with python scripts/step14e2d2/analysis/plot_clouds.py.
Only the PNG and PDF are for publication. Keep the self-contained viewer local.
"""

import base64
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/step14E2D2"
AUDIT = ROOT / "results/step14E2D2/gpu"
FIG = ROOT / "figures/step14E2D2"
GROUPS = ["G0", "G1", "G2", "G3", "G4"]
DESIGN = [
    "VGGT  /  original",
    "R4  /  original",
    "R4  /  rebuilt",
    "R4  /  rebuilt + fused",
    "VGGT  /  fused",
]
REF = ["G0", "G0", "G1", "G2", "G0"]
INK, MUTED, PANEL = "#11243b", "#425975", "#101e30"
ACCENT, TRACK = "#087675", "#fa6284"
# A common square-root color scale. Values above the last tick use its color.
CMAP = LinearSegmentedColormap.from_list(
    "distance", ["#526984", "#427fca", "#12d7be", "#fff486", "#ff922a"]
)
VMAX = 0.25
NORM = PowerNorm(0.5, 0, VMAX, clip=True)
EYE = (214, 34)


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"File changed since preflight: {path}")
    return path


def load():
    """Verify original archives and per-point identity before projection."""
    pre = json.loads((AUDIT / "preflight.json").read_text())
    with np.load(checked(OUT / "clouds.npz", pre["clouds"]), allow_pickle=False) as s:
        xyz = np.stack([s[g] for g in GROUPS])
        rgb = s["rgb"]
        ids = np.stack([s[k] for k in ("i", "x", "y")], axis=1)
    assert xyz.shape == (5, 24000, 3) and np.isfinite(xyz).all()
    assert rgb.dtype == np.uint8 and rgb.shape == (24000, 3)
    assert np.unique(ids, axis=0).shape == (24000, 3)
    np.testing.assert_array_equal(xyz[0], xyz[1])
    cams, records = [], []
    for g, x in zip(GROUPS, xyz):
        doc = checked(AUDIT / f"{g}_init.json", pre["init_records"][g])
        r = json.loads(doc.read_text())
        assert (
            r["group"] == g and r["xyz_sha"] == hashlib.sha256(x.tobytes()).hexdigest()
        )
        with np.load(
            checked(OUT / f"{g}.npz", r["scene_sha"]), allow_pickle=False
        ) as s:
            np.testing.assert_array_equal(s["ids"] % 15, np.tile(np.arange(15), 14))
            cams.append(s["c2w"].astype(float))
        records.append(r)
    cams = np.stack(cams)
    assert cams.shape == (5, 210, 4, 4)
    for i, j in ((0, 4), (1, 2), (1, 3)):
        np.testing.assert_array_equal(cams[i], cams[j])
    xyz = xyz.astype(float)
    delta = np.linalg.norm(xyz - xyz[[GROUPS.index(g) for g in REF]], axis=-1)
    for i in (3, 4):
        assert np.count_nonzero(delta[i]) == records[i]["points_changed"]

    # One rigid display transform for all groups, derived from G0 alone.
    # The ground-plane normal approximates up using the OpenCV camera axes.
    up = -cams[0, :, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    plane = xyz[0] - np.outer(xyz[0] @ up, up)
    right = np.linalg.eigh(np.cov(plane.T))[1][:, -1]
    if right[2] < 0:
        right *= -1
    basis = np.column_stack((right, np.cross(up, right), up))
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-6)
    q = xyz @ basis
    origin = (q[0].min(0) + q[0].max(0)) / 2
    return q - origin, rgb, cams[:, :, :3, 3] @ basis - origin, delta, records


def project(points, angles):
    a, e = np.deg2rad(angles)
    c, s, h, v = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    return points @ np.array([[c, s, 0], [-s * v, c * v, h], [s * h, -c * h, v]]).T


def draw_points(ax, p, colors, size, q, camera=None):
    """Orthographic projection, back to front. Never normalize groups separately."""
    lo = q.min(axis=(0, 1))[:2]
    hi = q.max(axis=(0, 1))[:2]
    mid = (hi + lo) / 2
    box = ax.get_position()
    ratio = (box.height / box.width) * (
        ax.figure.get_figheight() / ax.figure.get_figwidth()
    )
    width = np.max((hi - lo) / [1.0, ratio]) * 1.085
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(mid[0] - width / 2, mid[0] + width / 2)
    ax.set_ylim(mid[1] - width * ratio / 2, mid[1] + width * ratio / 2)
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    k = np.argsort(p[:, 2], kind="stable")
    ax.scatter(*p[k, :2].T, c=colors[k], s=size, lw=0, rasterized=True)
    if camera is not None:
        # TRAIN is ordered as 14 independent tracks of 15 frames each.
        # Never join the end of one track to the beginning of another.
        for path in camera.reshape(14, 15, 3):
            ax.plot(*path[:, :2].T, color=TRACK, alpha=0.9, lw=0.8, marker=".", ms=1.6)
    ax.add_line(
        Line2D(
            [0.052, 0.052 + 1 / width],
            [0.08, 0.08],
            transform=ax.transAxes,
            c="white",
            lw=1.6,
        )
    )
    ax.text(
        0.052 + 0.5 / width,
        0.106,
        "1",
        ha="center",
        transform=ax.transAxes,
        color="white",
        size=8,
    )


def round_px(x):
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def static(xyz, rgb, cams, delta, records):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(18, 9), dpi=150)
    fig.text(0.023, 0.945, "Initial point clouds", weight="bold", size=24, color=INK)
    fig.text(
        0.977,
        0.95,
        "office_2     /     210 TRAIN views     /     24,000 matched points per group",
        ha="right",
        color=MUTED,
        size=12.5,
    )
    fig.text(0.023, 0.886, "A     Source RGB", color=ACCENT, weight="bold", size=15)
    fig.text(
        0.191,
        0.886,
        "Same 3D view and scale across groups.  G0 and G1 have identical XYZ.",
        color=MUTED,
        size=12,
    )
    top = project(xyz, EYE)
    plan = project(xyz, (0, 90))
    tracks = project(cams, (0, 90))
    for i, (g, title, ref) in enumerate(zip(GROUPS, DESIGN, REF)):
        x = 0.023 + 0.192 * i
        fig.text(x, 0.84, g, color=INK, weight="bold", size=14)
        fig.text(x + 0.03, 0.841, title, color=INK, size=12)
        draw_points(fig.add_axes((x, 0.526, 0.186, 0.296)), top[i], rgb / 255, 2.7, top)
        fig.text(x, 0.493, "Median ray error", color=MUTED, size=11)
        fig.text(
            x + 0.186,
            0.493,
            round_px(records[i]["source_px_median"]) + " px",
            color=INK,
            ha="right",
            size=11.5,
            weight="bold",
        )
        note = "Reference" if not i else f"{g}  vs  {ref}"
        fig.text(x, 0.38, note, color=INK, weight="bold", size=12.5)
        if i:
            fig.text(
                x + 0.186,
                0.38,
                f"{np.count_nonzero(delta[i]):,} moved",
                color=MUTED,
                ha="right",
                size=11,
            )
        draw_points(
            fig.add_axes((x, 0.13, 0.186, 0.235)),
            plan[i],
            CMAP(NORM(delta[i])),
            1.3,
            plan,
            tracks[i],
        )
        if i:
            p50, p95 = np.percentile(delta[i], [50, 95])
            fig.text(
                x, 0.097, f"Median  {p50:.4f}      P95  {p95:.4f}", color=INK, size=11
            )
        else:
            fig.text(x, 0.097, "Raw E5a initialization", color=MUTED, size=11)
    fig.text(0.023, 0.43, "B     3D displacement", color=ACCENT, weight="bold", size=15)
    fig.text(0.191, 0.43, "Top view", color=MUTED, size=12)
    fig.add_artist(
        Line2D(
            [0.279, 0.297],
            [0.436, 0.436],
            transform=fig.transFigure,
            c=TRACK,
            lw=2,
            marker=".",
            ms=6,
        )
    )
    fig.text(0.306, 0.43, "Camera tracks", color=MUTED, size=12)
    fig.text(0.45, 0.43, "Motion (sqrt scale)", color=MUTED, size=12)
    scale = fig.add_axes((0.57, 0.426, 0.407, 0.021))
    scale.imshow(
        np.linspace(0, 1, 256)[None], aspect="auto", cmap=CMAP, extent=(0, 1, 0, 1)
    )
    scale.set_xticks(
        np.linspace(0, 1, 6),
        [f"{t:g}" for t in VMAX * np.linspace(0, 1, 6)[:-1] ** 2] + [f"≥{VMAX:g}"],
    )
    scale.set_yticks([])
    scale.tick_params(length=0, labelsize=10, labelcolor=MUTED)
    for spine in scale.spines.values():
        spine.set_visible(False)
    fig.text(
        0.023,
        0.032,
        "Distances and scale bars are in E5a visual units.  "
        "Point motion uses matched source pixels.  Ray error measures reprojection to the source pixel.",
        color=MUTED,
        size=11.5,
    )
    FIG.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"initial_clouds.{ext}", dpi=220)
    plt.close(fig)


def encode(arr, dtype):
    return base64.b64encode(np.asarray(arr, dtype=dtype).tobytes()).decode("ascii")


def viewer(xyz, rgb, cams, delta, records):
    """Embed typed arrays in an offline viewer. No paths, pixel IDs or external assets."""
    payload = dict(
        xyz=encode(xyz, "<f4"),
        cameras=encode(cams, "<f4"),
        rgb=encode(rgb, "u1"),
        movement=encode(CMAP(NORM(delta), bytes=True)[..., :3], "u1"),
        legend=[matplotlib.colors.to_hex(CMAP(t)) for t in np.linspace(0, 1, 5)],
        vmax=VMAX,
        eye=EYE,
        titles=DESIGN,
        refs=REF,
        errors=[round_px(r["source_px_median"]) for r in records],
        moved=np.count_nonzero(delta, axis=1).tolist(),
        p95=[float(t) for t in np.percentile(delta, 95, axis=1)],
    )
    path = OUT / "initial_clouds.html"
    path.write_text(VIEWER.replace("__DATA__", json.dumps(payload)), encoding="utf-8")


VIEWER = """<!doctype html>
<html lang="zh-CN"><head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Step14E-2D-2 · 初始点云</title>
<style>
* {box-sizing:border-box}
body {margin:0;padding:2.5vw;background:#f4f7fa;color:#11243b;font:15px/1.5 system-ui,sans-serif}
header, main, nav {display:flex;gap:16px;align-items:center;justify-content:space-between}
header {flex-wrap:wrap}
h1 {font-size:clamp(21px,2vw,34px);margin:0}
p {color:#425975;margin:.6em 0}
nav {justify-content:flex-start;flex-wrap:wrap;margin:1.3em 0;gap:10px}
button,select {padding:.45em .8em;border:1px solid #aec0ce;border-radius:6px;background:white;color:#11243b;font:inherit;cursor:pointer}
button:hover {background:#11243b;color:white}
input {accent-color:#087675;vertical-align:middle}
section {width:calc(50% - 8px)}
select {width:100%;font-weight:600}
canvas {background:#101e30;display:block;width:100%;height:clamp(270px,37vw,64vh);touch-action:none;cursor:grab}
canvas:active {cursor:grabbing}
main {align-items:start}
output {display:block;font:14px/1.8 system-ui,sans-serif;font-variant-numeric:tabular-nums;padding:.5em 0}
#legend {display:inline-block;vertical-align:middle;width:150px;height:10px}
@media(max-width:780px){main{flex-wrap:wrap} section{width:100%}}
</style></head><body>
<header><h1>五组初始点云对照</h1><span>Step14E-2D-2 &nbsp; / &nbsp; office_2 &nbsp; / &nbsp; TRAIN 210 帧 &nbsp; / &nbsp; 每组 24,000 点</span></header>
<p>两侧同步旋转和缩放。拖动旋转，按住 Shift 拖动平移，滚轮放大或缩小。G0 与 G1 的点坐标完全相同，相机不同。</p>
<nav>
<button id="reset">重置视角</button><button id="overhead">俯视</button>
<label><input id="tracks" type="checkbox" checked> 相机轨迹</label>
<label>点大小 <input id="size" type="range" min="1" max="5" value="2" step=".5"></label>
<label><input id="motion" type="checkbox"> 三维位移着色（平方根色标）</label>
<span id="key" hidden>0 &nbsp;<b id="legend"></b> &nbsp;≥ <span id="maxval"></span></span>
</nav>
<main>
<section><select aria-label="左侧实验组"></select><canvas></canvas><output></output></section>
<section><select aria-label="右侧实验组"></select><canvas></canvas><output></output></section>
</main>
<p>点的颜色默认来自相同的 TRAIN 像素。位移指同一来源点相对标注参照组的三维欧氏距离，采用 E5a 视觉单位。红线为 14 条训练轨迹，白色标尺长 1 个视觉单位。</p>
<script>
"use strict";
const data=__DATA__;
const el=id=>document.getElementById(id);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const xyz=new Float32Array(bytes(data.xyz).buffer), cams=new Float32Array(bytes(data.cameras).buffer);
const rgb=bytes(data.rgb), movement=bytes(data.movement), n=24000;
const panels=Array.from(document.querySelectorAll("section"),s=>({
  select:s.querySelector("select"), canvas:s.querySelector("canvas"), label:s.querySelector("output")
}));
let yaw,pitch,zoom,dx,dy,pending=false;
function reset(top) {
  yaw=top?0:data.eye[0]*Math.PI/180; pitch=top?Math.PI/2:data.eye[1]*Math.PI/180;
  zoom=1; dx=0; dy=0; requestDraw();
}
function requestDraw() {
  if(pending) return;
  pending=true;
  requestAnimationFrame(()=>{
    pending=false;
    el("key").hidden=!el("motion").checked;
    panels.forEach(draw);
  });
}
function draw({select, canvas, label}) {
  const dpr=Math.min(window.devicePixelRatio||1,2), w=Math.round(canvas.clientWidth*dpr), h=Math.round(canvas.clientHeight*dpr);
  if(!w||!h) return;
  if(canvas.width!==w||canvas.height!==h) {canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext("2d"), img=ctx.createImageData(w,h), pixels=img.data;
  const depth=new Float32Array(w*h).fill(-Infinity);
  const g=select.selectedIndex, motion=el("motion").checked, colors=motion?movement:rgb;
  const scale=Math.min(w/10.5,h/8.8)*zoom, cx=w/2+dx*dpr, cy=h/2+dy*dpr;
  const c=Math.cos(yaw),s=Math.sin(yaw),v=Math.sin(pitch),b=Math.cos(pitch);
  const radius=Math.max(1,Math.ceil(el("size").value*dpr/2)), r2=radius*radius;
  for(let i=0;i<n;i++){
    const j=3*(n*g+i), f=motion?j:3*i;
    const x=xyz[j], y=xyz[j+1], z=xyz[j+2], q=c*y-s*x;
    const u=Math.round(cx+scale*(c*x+s*y)), t=Math.round(cy-scale*(v*q+b*z)), d=v*z-b*q;
    if (u<-radius||t<-radius||u>=w+radius||t>=h+radius) continue;
    for(let a=-radius; a<=radius; a++) for(let k=-radius; k<=radius; k++) {
      if(a*a+k*k>r2||u+a<0||u+a>=w||t+k<0||t+k>=h) continue;
      const pos=(t+k)*w+u+a;
      if(d<=depth[pos]) continue;
      depth[pos]=d;
      pixels[pos*4]=colors[f]; pixels[pos*4+1]=colors[f+1]; pixels[pos*4+2]=colors[f+2]; pixels[pos*4+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  if(el("tracks").checked) {
    ctx.strokeStyle="#fa6284";ctx.lineWidth=1.6*dpr;ctx.beginPath();
    for(let i=0;i<210;i++) {
      const j=3*(210*g+i),x=cams[j],y=cams[j+1],z=cams[j+2];
      const u=cx+scale*(c*x+s*y),t=cy-scale*(v*(c*y-s*x)+b*z);
      if(i%15===0) ctx.moveTo(u,t); else ctx.lineTo(u,t);
    }
    ctx.stroke();
  }
  ctx.fillStyle="#fff";ctx.fillRect(18*dpr,h-18*dpr,scale,2*dpr);
  label.textContent="相对 "+data.refs[g]+" 移动 "+data.moved[g].toLocaleString("en-US")+" 点 · 位移 P95 "+
    data.p95[g].toFixed(4)+" · 源像素重投影误差中位数 "+data.errors[g]+" px";
}
panels.forEach(({select,canvas},side)=>{
  data.titles.forEach((t,i)=>select.add(new Option("G"+i+"    "+t,i)));
  select.selectedIndex=side?2:1;
  select.onchange=requestDraw;
  let held=null;
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);held=e;};
  canvas.onpointermove=e=>{
    if(!held||held.pointerId!==e.pointerId) return;
    const x=e.clientX-held.clientX, y=e.clientY-held.clientY;held=e;
    if(e.shiftKey) {dx+=x;dy+=y;}
    else {yaw-=x*.008;pitch=Math.max(-Math.PI/2,Math.min(Math.PI/2,pitch+y*.008));}
    requestDraw();
  };
  canvas.onlostpointercapture=()=>{held=null;};
  canvas.addEventListener("wheel",e=>{
    e.preventDefault();
    zoom=Math.max(.45,Math.min(6,zoom*Math.exp(-e.deltaY*.0015)));
    requestDraw();
  },{passive:false});
});
el("reset").onclick=()=>reset(false);
el("overhead").onclick=()=>reset(true);
el("legend").style.background="linear-gradient(to right,"+data.legend.join(",")+")";
el("maxval").textContent=data.vmax;
for(const id of ["size","tracks","motion"]) el(id).oninput=requestDraw;
window.addEventListener("resize",requestDraw);
reset(false);
</script></body></html>"""


if __name__ == "__main__":
    inputs = load()
    static(*inputs)
    viewer(*inputs)
