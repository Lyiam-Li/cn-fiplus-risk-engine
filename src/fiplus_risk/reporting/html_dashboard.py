"""零外部依赖、自包含离线 HTML 交互看板（Base64 内嵌 6 张图表与交互标签页）。"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd


def _img_b64(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _df_html(df: pd.DataFrame, max_rows: int = 40) -> str:
    if df is None or df.empty:
        return "<p class='muted'>暂无记录</p>"
    show = df.head(max_rows).copy()
    for col in show.select_dtypes(include=["float64", "float32"]).columns:
        show[col] = show[col].map(lambda x: "" if pd.isna(x) else f"{x:,.4f}" if abs(x) < 10 else f"{x:,.2f}")
    return show.to_html(index=False, classes="data-table", border=0)


def build_offline_html_dashboard(
    out_path: Path,
    title: str,
    subtitle: str,
    kpis: list[tuple[str, str, str]],
    chart_paths: dict[str, Path],
    tables: dict[str, pd.DataFrame],
) -> Path:
    kpi_html = "".join(
        f"<div class='kpi-card'><div class='kpi-label'>{html.escape(lbl)}</div>"
        f"<div class='kpi-val'>{html.escape(val)}</div>"
        f"<div class='kpi-sub'>{html.escape(sub)}</div></div>"
        for lbl, val, sub in kpis
    )

    tabs = [
        ("overview", "总览与曲线", ["01_curve", "03_var"], ["var_summary", "alerts_summary"]),
        ("pricing", "定价与KRD", ["02_krd"], ["pricing", "krd", "reval"]),
        ("var_bt", "VaR/ES与巴塞尔检验", ["03_var", "04_euler"], ["basel_bt", "es_test"]),
        ("ccp", "CCP保证金风控", ["05_ccp"], ["ccp_summary"]),
        ("stress", "极端压力与反向压测", ["06_stress"], ["hist_stress", "hypo_stress", "reverse_stress"]),
    ]

    nav_btns = []
    tab_panels = []
    for idx, (tid, tlabel, c_keys, t_keys) in enumerate(tabs):
        active = "active" if idx == 0 else ""
        nav_btns.append(f"<button class='tab-btn {active}' onclick=\"openTab('{tid}', this)\">{html.escape(tlabel)}</button>")
        imgs_html = "".join(
            f"<div class='card'><img src='{_img_b64(chart_paths[ck])}' alt='{ck}'/></div>"
            for ck in c_keys if ck in chart_paths and chart_paths[ck].exists()
        )
        tbls_html = "".join(
            f"<div class='card'><h3>{html.escape(tk)}</h3><div class='table-wrap'>{_df_html(tables.get(tk, pd.DataFrame()))}</div></div>"
            for tk in t_keys
        )
        tab_panels.append(f"<div id='{tid}' class='tab-panel {active}'>{imgs_html}{tbls_html}</div>")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  body {{ margin:0; font-family:'Microsoft YaHei','PingFang SC',sans-serif; background:#F1F5F9; color:#0F172A; }}
  header {{ background:linear-gradient(120deg,#1B365D,#0F4C81); color:#fff; padding:24px 36px; }}
  header h1 {{ margin:0 0 6px; font-size:22px; }}
  header p {{ margin:0; opacity:0.88; font-size:13px; }}
  .container {{ max-width:1360px; margin:20px auto 40px; padding:0 24px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin-bottom:20px; }}
  .kpi-card {{ background:#fff; border-radius:10px; padding:16px 18px; box-shadow:0 1px 4px rgba(15,23,42,0.08); border-left:4px solid #1B365D; }}
  .kpi-label {{ font-size:12px; color:#64748B; }}
  .kpi-val {{ font-size:22px; font-weight:700; color:#1B365D; margin:6px 0 3px; }}
  .kpi-sub {{ font-size:11px; color:#475569; }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }}
  .tab-btn {{ border:1px solid #CBD5E1; background:#fff; color:#334155; padding:9px 18px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }}
  .tab-btn.active {{ background:#1B365D; color:#fff; border-color:#1B365D; }}
  .tab-panel {{ display:none; }}
  .tab-panel.active {{ display:block; }}
  .card {{ background:#fff; border-radius:10px; padding:18px; margin-bottom:16px; box-shadow:0 1px 4px rgba(15,23,42,0.08); }}
  .card h3 {{ margin:0 0 12px; font-size:15px; color:#1B365D; }}
  .card img {{ width:100%; height:auto; border-radius:6px; }}
  .table-wrap {{ overflow-x:auto; }}
  .data-table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  .data-table th {{ background:#F8FAFC; color:#1E293B; font-weight:600; padding:8px 10px; border-bottom:2px solid #CBD5E1; text-align:right; white-space:nowrap; }}
  .data-table th:first-child, .data-table td:first-child {{ text-align:left; }}
  .data-table td {{ padding:7px 10px; border-bottom:1px solid #E2E8F0; text-align:right; white-space:nowrap; }}
  .data-table tr:hover {{ background:#F8FAFC; }}
  .muted {{ color:#94A3B8; font-size:12px; }}
  footer {{ text-align:center; color:#64748B; font-size:12px; padding:16px; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(subtitle)}</p>
</header>
<div class="container">
  <div class="kpi-grid">{kpi_html}</div>
  <div class="tabs">{''.join(nav_btns)}</div>
  {''.join(tab_panels)}
</div>
<footer>cn-fiplus-risk-engine · 零依赖离线自包含风控看板 · 作者：李尧</footer>
<script>
function openTab(id, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
