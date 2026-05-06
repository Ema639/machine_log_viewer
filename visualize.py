#!/usr/bin/env python3
"""
Machine Log Visualizer
Визуализация логов станка из .db файла.

Использование:
  python visualize.py <db_file> [--limits limits.json] [--out report.html]

Пример limits.json:
  {
    "v2": {"lsl": 3.30, "usl": 3.44, "label": "Ток пресса (А)"},
    "v3": {"lsl": 1.00, "usl": 1.20, "label": "Глубина штамповки (мм)"},
    "v4": {"lsl": 0.22, "usl": 0.32, "label": "Усилие (кН)"}
  }

Если --limits не указан, границы допуска рассчитываются автоматически как mean ± 3σ
(процесс считается «собственным стандартом», Cpk при этом будет равен 1.0).
"""

import argparse
import json
import sqlite3
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats


# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_data(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT * FROM cycles ORDER BY ts", conn
    )
    param_names = pd.read_sql_query("SELECT * FROM param_names", conn)
    conn.close()
    df["ts"] = pd.to_datetime(df["ts"])
    return df, param_names


def detect_active_params(df: pd.DataFrame) -> list[str]:
    """Параметры с реальным разбросом (не константы, не все нули)."""
    result = []
    for col in [f"v{i}" for i in range(1, 31)]:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        if s.nunique() > 1 and s.std() > 0:
            result.append(col)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Statistics & capability
# ──────────────────────────────────────────────────────────────────────────────

def compute_stats(s: pd.Series, usl=None, lsl=None) -> dict:
    mean = s.mean()
    sigma = s.std(ddof=1)
    d = {
        "n":      len(s),
        "mean":   mean,
        "sigma":  sigma,
        "min":    s.min(),
        "p5":     s.quantile(0.05),
        "p25":    s.quantile(0.25),
        "median": s.median(),
        "p75":    s.quantile(0.75),
        "p95":    s.quantile(0.95),
        "max":    s.max(),
        "range":  s.max() - s.min(),
    }

    if usl is not None and lsl is not None and sigma > 0:
        cp  = (usl - lsl) / (6 * sigma)
        cpu = (usl - mean) / (3 * sigma)
        cpl = (mean - lsl) / (3 * sigma)
        cpk = min(cpu, cpl)
        # % out of spec
        pct_above = (s > usl).mean() * 100
        pct_below = (s < lsl).mean() * 100
        d.update({"lsl": lsl, "usl": usl,
                  "cp": cp, "cpu": cpu, "cpl": cpl, "cpk": cpk,
                  "pct_above_usl": pct_above, "pct_below_lsl": pct_below})
    else:
        d.update({"lsl": None, "usl": None,
                  "cp": None, "cpu": None, "cpl": None, "cpk": None,
                  "pct_above_usl": None, "pct_below_lsl": None})
    return d


def cpk_color(cpk) -> str:
    if cpk is None:
        return "#888888"
    if cpk >= 1.67:
        return "#2ecc71"   # green – excellent
    if cpk >= 1.33:
        return "#27ae60"   # green – good
    if cpk >= 1.0:
        return "#f39c12"   # orange – acceptable
    return "#e74c3c"       # red – out of control


# ──────────────────────────────────────────────────────────────────────────────
# Individual chart builders
# ──────────────────────────────────────────────────────────────────────────────

ROLLING_N = 500   # window for rolling statistics on control chart
MAX_SCATTER_POINTS = 8000  # max raw points shown in control chart (stats use all)


def _control_chart(df: pd.DataFrame, col: str, st: dict, label: str) -> go.Figure:
    """Time-series control chart with UCL / CL / LCL."""
    s = df[col]
    ts = df["ts"]
    mean, sigma = st["mean"], st["sigma"]
    ucl, lcl = mean + 3 * sigma, mean - 3 * sigma

    # Rolling mean on full data
    rolling_mean = s.rolling(ROLLING_N, center=True, min_periods=1).mean()

    # Downsample for scatter display only (keeps file size reasonable)
    step = max(1, len(s) // MAX_SCATTER_POINTS)
    s_disp   = s.iloc[::step]
    ts_disp  = ts.iloc[::step]
    rm_disp  = rolling_mean.iloc[::step]

    # Out-of-spec coloring on downsampled points
    colors = []
    for v in s_disp:
        if st["usl"] is not None and v > st["usl"]:
            colors.append("#e74c3c")
        elif st["lsl"] is not None and v < st["lsl"]:
            colors.append("#e74c3c")
        elif v > ucl or v < lcl:
            colors.append("#f39c12")
        else:
            colors.append("rgba(52,152,219,0.4)")

    fig = go.Figure()

    # Raw values (downsampled for display)
    note = f" (показан каждый {step}-й из {len(s):,})" if step > 1 else ""
    fig.add_trace(go.Scattergl(
        x=ts_disp, y=s_disp,
        mode="markers",
        marker=dict(size=2, color=colors),
        name=f"Значение{note}",
        showlegend=True,
    ))

    # Rolling mean (downsampled)
    fig.add_trace(go.Scatter(
        x=ts_disp, y=rm_disp,
        mode="lines",
        line=dict(color="#2c3e50", width=1.5),
        name=f"Скользящее среднее (n={ROLLING_N})",
    ))

    # CL / UCL / LCL
    for y_val, name, dash, color in [
        (mean, "CL (среднее)",    "solid",  "#2980b9"),
        (ucl,  "UCL (+3σ)",       "dash",   "#e67e22"),
        (lcl,  "LCL (−3σ)",       "dash",   "#e67e22"),
    ]:
        fig.add_hline(y=y_val, line_dash=dash, line_color=color,
                      annotation_text=f" {name}: {y_val:.5g}",
                      annotation_position="top right")

    # Spec limits
    if st["usl"] is not None:
        fig.add_hline(y=st["usl"], line_dash="dot", line_color="#e74c3c",
                      annotation_text=f" USL: {st['usl']:.5g}",
                      annotation_position="top right")
        fig.add_hline(y=st["lsl"], line_dash="dot", line_color="#e74c3c",
                      annotation_text=f" LSL: {st['lsl']:.5g}",
                      annotation_position="bottom right")

    fig.update_layout(
        title=f"Карта контроля: {label}",
        xaxis_title="Время",
        yaxis_title=label,
        height=400,
        margin=dict(l=60, r=40, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def _histogram(s: pd.Series, st: dict, label: str) -> go.Figure:
    """Histogram with normal distribution fit and spec limits."""
    fig = go.Figure()

    # Cap histogram data (stats already computed on full set)
    s_hist = s if len(s) <= 50_000 else s.sample(50_000, random_state=42)

    # Histogram
    fig.add_trace(go.Histogram(
        x=s_hist,
        nbinsx=80,
        name="Частота",
        marker_color="rgba(52,152,219,0.6)",
        marker_line=dict(color="rgba(52,152,219,1)", width=0.3),
        histnorm="probability density",
    ))

    # Normal distribution fit
    xs = np.linspace(s.min(), s.max(), 400)
    pdf = scipy_stats.norm.pdf(xs, st["mean"], st["sigma"])
    fig.add_trace(go.Scatter(
        x=xs, y=pdf,
        mode="lines",
        line=dict(color="#2c3e50", width=2),
        name="Норм. распределение",
    ))

    # Spec limits
    if st["usl"] is not None:
        for x_val, name, color in [
            (st["usl"], "USL", "#e74c3c"),
            (st["lsl"], "LSL", "#e74c3c"),
        ]:
            fig.add_vline(x=x_val, line_dash="dot", line_color=color,
                          annotation_text=f" {name}: {x_val:.5g}",
                          annotation_position="top")

    # ±3σ lines
    for mult, color in [(-3, "#e67e22"), (3, "#e67e22")]:
        fig.add_vline(x=st["mean"] + mult * st["sigma"],
                      line_dash="dash", line_color=color,
                      annotation_text=f" {mult:+d}σ",
                      annotation_position="top")

    fig.update_layout(
        title=f"Распределение: {label}",
        xaxis_title=label,
        yaxis_title="Плотность вероятности",
        height=350,
        margin=dict(l=60, r=40, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _rolling_trend(df: pd.DataFrame, params: list[str], labels: dict[str, str]) -> go.Figure:
    """Normalised rolling-mean trend for all active params on one chart."""
    fig = go.Figure()
    palette = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#c0392b"]
    step = max(1, len(df) // MAX_SCATTER_POINTS)
    for i, col in enumerate(params):
        s = df[col]
        rm = s.rolling(ROLLING_N, center=True, min_periods=1).mean()
        # Z-score normalise for comparability
        z = (rm - rm.mean()) / rm.std() if rm.std() > 0 else rm
        fig.add_trace(go.Scattergl(
            x=df["ts"].iloc[::step], y=z.iloc[::step],
            mode="lines",
            line=dict(color=palette[i % len(palette)], width=1.2),
            name=labels.get(col, col),
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="#aaaaaa")
    fig.update_layout(
        title=f"Тренды скользящих средних (нормализованы, окно={ROLLING_N} цикл.)",
        xaxis_title="Время",
        yaxis_title="Отклонение от среднего (σ)",
        height=380,
        margin=dict(l=60, r=40, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def _boxplots(df: pd.DataFrame, params: list[str], labels: dict[str, str],
              stats_map: dict) -> go.Figure:
    """Box-plots for all active parameters (separate y-axes via normalisation)."""
    fig = go.Figure()
    palette = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#c0392b"]
    for i, col in enumerate(params):
        s = df[col]
        st = stats_map[col]
        # Normalise to z-scores for display on single axis
        z = (s - st["mean"]) / st["sigma"] if st["sigma"] > 0 else s
        fig.add_trace(go.Box(
            y=z,
            name=labels.get(col, col),
            boxpoints="outliers",
            marker=dict(color=palette[i % len(palette)], size=2, opacity=0.5),
            line=dict(color=palette[i % len(palette)]),
            fillcolor=f"rgba{tuple(list(bytes.fromhex(palette[i % len(palette)][1:])) + [40])}",
        ))
    fig.add_hline(y=3,  line_dash="dash", line_color="#e67e22",
                  annotation_text=" +3σ")
    fig.add_hline(y=-3, line_dash="dash", line_color="#e67e22",
                  annotation_text=" −3σ")
    fig.update_layout(
        title="Box-plot (нормализованные значения, z-scores)",
        yaxis_title="z-score",
        height=380,
        margin=dict(l=60, r=40, t=50, b=50),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Summary tables
# ──────────────────────────────────────────────────────────────────────────────

def _stats_table_html(stats_map: dict, labels: dict) -> str:
    rows = []
    for col, st in stats_map.items():
        lbl = labels.get(col, col)
        rows.append(f"""
        <tr>
          <td><b>{lbl}</b></td>
          <td>{st['n']:,}</td>
          <td>{st['mean']:.5g}</td>
          <td>{st['sigma']:.5g}</td>
          <td>{st['min']:.5g}</td>
          <td>{st['p5']:.5g}</td>
          <td>{st['p25']:.5g}</td>
          <td>{st['median']:.5g}</td>
          <td>{st['p75']:.5g}</td>
          <td>{st['p95']:.5g}</td>
          <td>{st['max']:.5g}</td>
          <td>{st['range']:.5g}</td>
        </tr>""")

    return f"""
    <table class="stat-table">
      <thead>
        <tr>
          <th>Параметр</th><th>N</th><th>Среднее</th><th>σ</th>
          <th>Min</th><th>P5</th><th>P25</th><th>Медиана</th>
          <th>P75</th><th>P95</th><th>Max</th><th>Размах</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>"""


def _cpk_table_html(stats_map: dict, labels: dict) -> str:
    has_limits = any(st["cpk"] is not None for st in stats_map.values())

    if not has_limits:
        return """<p class="note">
          Границы допуска не заданы. Передайте файл --limits для расчёта Cpk.<br>
          Без границ допуска Cpk не имеет смысла (процесс сравнивается сам с собой).
        </p>"""

    rows = []
    for col, st in stats_map.items():
        lbl = labels.get(col, col)
        cpk = st["cpk"]
        color = cpk_color(cpk)

        def fmt(v):
            return f"{v:.3f}" if v is not None else "—"

        def fmt_pct(v):
            return f"{v:.4f}%" if v is not None else "—"

        rows.append(f"""
        <tr>
          <td><b>{lbl}</b></td>
          <td>{fmt(st['lsl'])}</td>
          <td>{fmt(st['usl'])}</td>
          <td>{fmt(st['cp'])}</td>
          <td>{fmt(st['cpu'])}</td>
          <td>{fmt(st['cpl'])}</td>
          <td style="color:{color}; font-weight:bold; font-size:1.1em">{fmt(cpk)}</td>
          <td>{fmt_pct(st['pct_below_lsl'])}</td>
          <td>{fmt_pct(st['pct_above_usl'])}</td>
        </tr>""")

    legend = """
    <p class="cpk-legend">
      Cpk ≥ 1.67 <span style="color:#2ecc71">■</span> Отлично &nbsp;|&nbsp;
      1.33 ≤ Cpk &lt; 1.67 <span style="color:#27ae60">■</span> Хорошо &nbsp;|&nbsp;
      1.00 ≤ Cpk &lt; 1.33 <span style="color:#f39c12">■</span> Приемлемо &nbsp;|&nbsp;
      Cpk &lt; 1.00 <span style="color:#e74c3c">■</span> Не в норме
    </p>"""

    return f"""
    <table class="stat-table">
      <thead>
        <tr>
          <th>Параметр</th><th>LSL</th><th>USL</th>
          <th>Cp</th><th>Cpu</th><th>Cpl</th><th>Cpk</th>
          <th>% &lt; LSL</th><th>% &gt; USL</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    {legend}"""


# ──────────────────────────────────────────────────────────────────────────────
# Shift summary block
# ──────────────────────────────────────────────────────────────────────────────

def _shift_summary_html(df: pd.DataFrame, part_number: str, db_name: str) -> str:
    t0, t1 = df["ts"].min(), df["ts"].max()
    duration = t1 - t0
    total_h = duration.total_seconds() / 3600
    cycles_per_hour = len(df) / total_h if total_h > 0 else 0
    cycle_time_s = duration.total_seconds() / len(df) if len(df) > 0 else 0

    return f"""
    <div class="summary-box">
      <div class="summary-item"><span class="summary-label">Файл</span>
        <span class="summary-value">{db_name}</span></div>
      <div class="summary-item"><span class="summary-label">Артикул (Part #)</span>
        <span class="summary-value">{part_number}</span></div>
      <div class="summary-item"><span class="summary-label">Начало смены</span>
        <span class="summary-value">{t0.strftime('%Y-%m-%d %H:%M:%S')}</span></div>
      <div class="summary-item"><span class="summary-label">Конец смены</span>
        <span class="summary-value">{t1.strftime('%Y-%m-%d %H:%M:%S')}</span></div>
      <div class="summary-item"><span class="summary-label">Длительность</span>
        <span class="summary-value">{int(total_h)}ч {int((total_h % 1)*60)}мин</span></div>
      <div class="summary-item"><span class="summary-label">Всего циклов</span>
        <span class="summary-value">{len(df):,}</span></div>
      <div class="summary-item"><span class="summary-label">Цикл. / час</span>
        <span class="summary-value">{cycles_per_hour:.0f}</span></div>
      <div class="summary-item"><span class="summary-label">Время цикла</span>
        <span class="summary-value">{cycle_time_s:.3f} с</span></div>
    </div>"""


# ──────────────────────────────────────────────────────────────────────────────
# HTML assembly
# ──────────────────────────────────────────────────────────────────────────────

CSS = """
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; background:#f4f6f8; color:#2c3e50; margin:0; padding:0; }
  h1   { background:#2c3e50; color:#fff; padding:18px 32px; margin:0; font-size:1.5em; }
  h2   { color:#2c3e50; border-left:4px solid #2980b9; padding-left:12px; margin:32px 32px 12px; }
  h3   { color:#555; margin:24px 32px 8px; }
  .container { max-width:1400px; margin:0 auto; padding:0 32px 48px; }
  .summary-box {
    display:flex; flex-wrap:wrap; gap:16px;
    background:#fff; border-radius:8px; padding:20px 24px;
    box-shadow:0 1px 4px rgba(0,0,0,.1); margin:20px 0;
  }
  .summary-item { display:flex; flex-direction:column; min-width:160px; }
  .summary-label { font-size:.75em; color:#888; text-transform:uppercase; letter-spacing:.05em; }
  .summary-value { font-size:1.05em; font-weight:600; color:#2c3e50; margin-top:2px; }
  .stat-table {
    width:100%; border-collapse:collapse;
    background:#fff; border-radius:8px; overflow:hidden;
    box-shadow:0 1px 4px rgba(0,0,0,.1);
  }
  .stat-table th {
    background:#2c3e50; color:#fff;
    padding:10px 14px; text-align:right; font-size:.82em; white-space:nowrap;
  }
  .stat-table th:first-child { text-align:left; }
  .stat-table td { padding:9px 14px; border-bottom:1px solid #ecf0f1; text-align:right; font-size:.88em; }
  .stat-table td:first-child { text-align:left; }
  .stat-table tr:last-child td { border-bottom:none; }
  .stat-table tr:hover td { background:#f8f9fa; }
  .chart-card {
    background:#fff; border-radius:8px;
    box-shadow:0 1px 4px rgba(0,0,0,.1);
    margin:16px 0; padding:8px 4px;
  }
  .note {
    background:#fef9e7; border:1px solid #f39c12;
    border-radius:6px; padding:12px 18px; color:#856404; margin:8px 0;
  }
  .cpk-legend { font-size:.82em; color:#555; margin-top:8px; }
  .section { margin:0 0 32px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media(max-width:900px) { .grid-2 { grid-template-columns:1fr; } }
</style>
"""


def build_html_report(df: pd.DataFrame, active_params: list[str],
                      labels: dict[str, str], stats_map: dict,
                      part_number: str, db_name: str) -> str:

    figs_control   = {}
    figs_histogram = {}
    for col in active_params:
        figs_control[col]   = _control_chart(df, col, stats_map[col], labels[col])
        figs_histogram[col] = _histogram(df[col], stats_map[col], labels[col])

    fig_trend   = _rolling_trend(df, active_params, labels)
    fig_boxplot = _boxplots(df, active_params, labels, stats_map)

    def fig_html(fig) -> str:
        return fig.to_html(full_html=False, include_plotlyjs=False,
                           config={"responsive": True, "scrollZoom": True})

    # Build per-parameter sections
    param_sections = []
    for col in active_params:
        lbl = labels[col]
        st = stats_map[col]
        cpk = st["cpk"]
        cpk_badge = ""
        if cpk is not None:
            color = cpk_color(cpk)
            cpk_badge = f' &nbsp;<span style="background:{color};color:#fff;' \
                        f'padding:2px 10px;border-radius:4px;font-size:.85em">Cpk={cpk:.3f}</span>'

        param_sections.append(f"""
        <div class="section">
          <h2>{lbl}{cpk_badge}</h2>
          <div class="grid-2">
            <div class="chart-card">{fig_html(figs_control[col])}</div>
            <div class="chart-card">{fig_html(figs_histogram[col])}</div>
          </div>
        </div>""")

    # Plotly JS (CDN)
    plotly_cdn = ('<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"'
                  ' charset="utf-8"></script>')

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Лог станка — {part_number}</title>
  {plotly_cdn}
  {CSS}
</head>
<body>
  <h1>Анализ смены | Part # {part_number}</h1>
  <div class="container">

    <h2>Обзор смены</h2>
    {_shift_summary_html(df, part_number, db_name)}

    <h2>Статистика по параметрам</h2>
    <div class="section">{_stats_table_html(stats_map, labels)}</div>

    <h2>Анализ воспроизводимости (Cpk)</h2>
    <div class="section">{_cpk_table_html(stats_map, labels)}</div>

    <h2>Совместные тренды и ящики с усами</h2>
    <div class="grid-2">
      <div class="chart-card">{fig_html(fig_trend)}</div>
      <div class="chart-card">{fig_html(fig_boxplot)}</div>
    </div>

    {''.join(param_sections)}

  </div>
</body>
</html>"""
    return html


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Визуализация логов станка из .db файла",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("db", help="Путь к .db файлу")
    parser.add_argument(
        "--limits", metavar="FILE",
        help="JSON файл с границами допуска (LSL/USL) и названиями параметров"
    )
    parser.add_argument(
        "--out", metavar="FILE", default=None,
        help="Имя выходного HTML файла (по умолчанию: <db_name>_report.html)"
    )
    parser.add_argument(
        "--no-browser", action="store_true",
        help="Не открывать браузер автоматически"
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        sys.exit(f"Файл не найден: {db_path}")

    print(f"Загрузка данных из {db_path.name} …")
    df, param_names_df = load_data(str(db_path))
    print(f"  Загружено {len(df):,} циклов.")

    active_params = detect_active_params(df)
    if not active_params:
        sys.exit("Не найдено параметров с реальным разбросом значений.")
    print(f"  Активные параметры: {', '.join(active_params)}")

    # Parse part number from filename: "01-33566__2026-03-24.db" → "01-33566"
    stem = db_path.stem   # "01-33566__2026-03-24"
    part_number = stem.split("__")[0] if "__" in stem else stem

    # Load limits / labels
    limits_config: dict = {}
    if args.limits:
        with open(args.limits, encoding="utf-8") as f:
            limits_config = json.load(f)

    labels: dict[str, str] = {}
    for col in active_params:
        cfg = limits_config.get(col, {})
        labels[col] = cfg.get("label", col)

    # Compute statistics
    stats_map: dict[str, dict] = {}
    for col in active_params:
        cfg = limits_config.get(col, {})
        usl = cfg.get("usl")
        lsl = cfg.get("lsl")
        stats_map[col] = compute_stats(df[col], usl=usl, lsl=lsl)

    print("Построение отчёта …")
    html = build_html_report(df, active_params, labels, stats_map,
                             part_number, db_path.name)

    out_path = Path(args.out) if args.out else db_path.with_name(
        db_path.stem + "_report.html"
    )
    out_path.write_text(html, encoding="utf-8")
    print(f"Отчёт сохранён: {out_path}")

    if not args.no_browser:
        webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
