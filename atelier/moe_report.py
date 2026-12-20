"""Interactive HTML comparison report generator for MoE reverse painting."""

import base64
import json
from html import escape
from io import BytesIO

import numpy as np
from PIL import Image


def export_html(root, rows, samples, *, budget=None):
    db = {}
    options = []
    for row in rows:
        key = row["key"]
        _, label, medium = samples.get(key, (None, key, ""))
        options.append(
            f'<option value="{escape(key)}">{escape(label)} · {escape(medium)}</option>'
        )
        rev_dir = root / "review" / key
        prv = Image.open(rev_dir / "preview.png").convert("RGB")
        src_arr = (
            np.asarray(prv, dtype="int32") + np.load(rev_dir / "residual.npy")
        ).astype("uint8")
        buf = BytesIO()
        Image.fromarray(src_arr).save(buf, format="PNG")
        orig_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        moe_uri = (
            "data:image/png;base64,"
            + base64.b64encode((rev_dir / "preview.png").read_bytes()).decode()
        )
        r = row["route"]
        hf_note = f", 纹理比 {r['hf_rat']:.2f}" if r.get("hf_rat") is not None else ""
        base_note = "渐变铺底" if row.get("base_mode") == "soft_wash" else "平涂底"
        route_str = (
            f"自动路由：启用提线 (占比 {r['ink_frac'] * 100:.1f}%, 暗差 {r['mean_drop']:.1f}{hf_note})"
            if r["use_line"]
            else f"自动路由：无线稿{base_note} (暗差 {r['mean_drop']:.1f}{hf_note}, 剔除假线)"
        )
        exp_str = " · ".join(
            f"{k}:{v}" for k, v in sorted(row["expert_counts"].items())
        )
        refit_note = (
            f" · 重拟{row['refit_count']}" if row.get("refit_count") is not None else ""
        )
        flat_dir = root / "flat" / key
        base = flat_dir / (
            "flat.png" if row["base_mode"] == "soft_wash" else "preview.png"
        )
        base_uri = (
            "data:image/png;base64," + base64.b64encode(base.read_bytes()).decode()
        )
        db[key] = {
            "w": row["size"][0],
            "h": row["size"][1],
            "orig": orig_uri,
            "moe": moe_uri,
            "base": base_uri,
            "stats": f"{route_str} | MAE {row['flat_mae']:.2f} → {row['final_mae']:.2f}",
            "info": f"保留 {row['total_ops']} 步（{row['total_params']} 参数{refit_note}）| 专家分布: {exp_str}",
        }

    if budget is not None:
        budget_desc = (
            "按画风自适应预算"
            if str(budget).lower() == "auto"
            else f"全局目标 {budget} 步"
        )
    elif rows:
        budget_desc = f"实际保留 {' / '.join(str(r['total_ops']) for r in rows)} 步"
    else:
        budget_desc = "默认预算 240 步"

    html = f"""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Atelier · 图像重建对照</title>
<style>
*{{box-sizing:border-box}}body{{background:#13181d;color:#f3f5f7;font:15px/1.5 "Microsoft YaHei",sans-serif;margin:0}}main{{margin:auto;width:min(1200px,96%);padding:18px 0}}
header,nav,footer{{display:flex;align-items:center;flex-wrap:wrap;gap:10px}}header,footer{{justify-content:space-between}}h1{{font-size:21px;margin:4px 0}}small{{color:#81dece;letter-spacing:.15em}}
button,select{{background:#252e36;color:white;border:1px solid #455460;border-radius:7px;font:inherit;padding:7px 11px;cursor:pointer}}p,footer{{color:#b8c5cd;font-size:14px}}article{{overflow:auto;max-height:72vh;background:#0d1215;border-radius:8px}}
figure{{margin:auto;position:relative;touch-action:pan-y;cursor:ew-resize;user-select:none}}img{{width:100%;display:block;pointer-events:none}}#left,#bar{{position:absolute;top:0;bottom:0}}#bar{{width:2px;background:white;box-shadow:0 0 4px black}}#bar:before{{content:"↔";position:absolute;top:46%;left:-15px;background:white;border-radius:50%;width:32px;text-align:center;line-height:32px;color:black}}input{{width:100%;accent-color:#8bdeca}}b{{color:white}}footer{{padding:8px 0}}
</style>
<main><header><div><small>IMAGETOSTROKES　/　ATELIER</small><h1>图像重建对照</h1></div>
<nav><select id="work" aria-label="作品">{"".join(options)}</select><button id="mode">切换到铺色</button><button id="zoom">原尺寸</button></nav></header>
<footer><b>←　原图</b><span id="stats"></span><b id="rlabel">重建　→</b></footer>
<article><figure id="frame"><img id="right" alt="MoE"><img id="left" alt="原图"><div id="bar"></div></figure></article>
<input id="split" type="range" aria-label="分隔位置" min="0" max="100" value="50" step=".1">
<footer><span id="info"></span><span>拖动分隔线查看同一位置</span></footer>
<p>{budget_desc}。绘制操作从铺色层开始计数。拖动分隔线比较细节，切换到铺色可查看笔触添加前的画面。</p></main>
<script>
const data={json.dumps(db, ensure_ascii=False)}, $=id=>document.getElementById(id);let full=false,useBase=false;
function split(){{let n=$('split').value;$('left').style.clipPath='inset(0 '+(100-n)+'% 0 0)';$('bar').style.left=n+'%'}}
function show(){{
 const d=data[$('work').value];
 $('right').src=useBase?d.base:d.moe;$('left').src=d.orig;
 $('mode').textContent=useBase?'切换到重建':'切换到铺色';
 $('rlabel').textContent=useBase?'铺色　→':'重建　→';
 $('frame').style.width=full?d.w+'px':'min(100%, '+(70*d.w/d.h)+'vh)';
 $('zoom').textContent=full?'适应窗口':'原尺寸';
 $('stats').textContent=d.stats;$('info').textContent=d.info;split()
}}
$('work').onchange=show;$('split').oninput=split;$('zoom').onclick=()=>{{full=!full;show()}};$('mode').onclick=()=>{{useBase=!useBase;show()}};
function slide(e){{const r=$('frame').getBoundingClientRect();$('split').value=(e.clientX-r.left)*100/r.width;split()}}
$('frame').onpointerdown=e=>{{e.currentTarget.setPointerCapture(e.pointerId);slide(e)}};
$('frame').onpointermove=e=>{{if(e.currentTarget.hasPointerCapture(e.pointerId))slide(e)}};show()
</script></html>"""
    (root / "Atelier-MoE.html").write_text(html, encoding="utf8")
