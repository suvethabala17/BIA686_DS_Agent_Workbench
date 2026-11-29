"""Shared UI pieces: theme CSS, badges, cards, tables, chart helpers.

Rules for this module (and every page): the UI only DISPLAYS. Numbers come from ``dsagent.service`` (tool outputs or
resolved references); this code formats them, it never computes a statistic. Everything that came from an LLM or a
dataset (titles, column names, rationales) is HTML-escaped before it reaches ``unsafe_allow_html``.
"""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from dsagent import service

PAL = service.chart_palette()
BLUE, ORANGE, GREEN, PINK, SKY, VERM = (
    PAL["blue"],
    PAL["orange"],
    PAL["green"],
    PAL["pink"],
    PAL["sky"],
    PAL["vermillion"],
)
INK, MUTED, LINE, PANEL = "#1F2933", "#5F6B7A", "#E1E6EC", "#F3F6F9"

SEVERITY_STYLE: dict[str, tuple[str, str]] = {  # severity -> (text color, background)
    "critical": ("#FFFFFF", VERM),
    "high": ("#1F2933", ORANGE),
    "medium": ("#1F2933", SKY),
    "low": ("#1F2933", "#DDE3EA"),
    "info": ("#5F6B7A", "#EEF1F5"),
}
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
KIND_STYLE: dict[str, tuple[str, str, str]] = {  # decision kind -> (label, text, background)
    "policy": ("POLICY", "#FFFFFF", BLUE),
    "principal": ("PRINCIPAL", "#1F2933", "#DDE3EA"),
    "override": ("OVERRIDE", "#FFFFFF", VERM),
}

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.dsa-badge {{ display:inline-block; padding:1px 9px; border-radius:999px; font-size:0.72rem; font-weight:700;
  letter-spacing:.04em; text-transform:uppercase; vertical-align:middle; white-space:nowrap; }}
.dsa-chip {{ display:inline-block; padding:0 7px; margin:0 4px 2px 0; border-radius:6px; background:{PANEL};
  border:1px solid {LINE}; font-family:ui-monospace,Consolas,monospace; font-size:0.78rem; color:{INK}; }}
.dsa-muted {{ color:{MUTED}; font-size:0.85rem; }}
.dsa-title {{ font-weight:650; font-size:1.02rem; margin-left:.45rem; }}
.dsa-card {{ border:1px solid {LINE}; border-radius:10px; padding:.8rem 1rem; margin-bottom:.7rem; background:#fff; }}
.dsa-card.crit {{ border-left:5px solid {VERM}; }}
.dsa-card.high {{ border-left:5px solid {ORANGE}; }}
.dsa-callout {{ border-radius:10px; padding:.75rem 1rem; margin-bottom:.6rem; border:1px solid {LINE};
  border-left-width:5px; background:#fff; }}
.dsa-callout.crit {{ border-left-color:{VERM}; background:#FFF6F1; }}
.dsa-callout.policy {{ border-left-color:{BLUE}; background:#F1F8FD; }}
.dsa-callout.warn {{ border-left-color:{ORANGE}; background:#FFFAF0; }}
.dsa-callout.ok {{ border-left-color:{GREEN}; background:#F1FAF6; }}
.dsa-callout b {{ font-weight:650; }}
.dsa-kpi {{ border:1px solid {LINE}; border-radius:10px; padding:.7rem .9rem; background:#fff; min-height:104px; }}
.dsa-kpi .lab {{ font-size:.74rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em; font-weight:600; }}
.dsa-kpi .val {{ font-size:1.55rem; font-weight:700; line-height:1.25; color:{INK}; overflow-wrap:anywhere; }}
.dsa-kpi .sub {{ font-size:.8rem; color:{MUTED}; }}
table.dsa-table {{ width:100%; border-collapse:collapse; font-size:.86rem; }}
table.dsa-table th {{ text-align:left; padding:.45rem .6rem; border-bottom:2px solid {LINE}; color:{MUTED};
  font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; }}
table.dsa-table td {{ padding:.5rem .6rem; border-bottom:1px solid {LINE}; vertical-align:top; overflow-wrap:anywhere; }}
table.dsa-table tr.sel td {{ background:#FFF8E8; }}
.dsa-stepper {{ display:flex; align-items:flex-start; gap:0; width:100%; margin:.4rem 0 1rem 0; }}
.dsa-step {{ flex:1; text-align:center; position:relative; min-width:0; }}
.dsa-step .dot {{ width:30px; height:30px; border-radius:50%; margin:0 auto; display:flex; align-items:center;
  justify-content:center; font-weight:700; font-size:.85rem; border:2px solid {LINE}; background:#fff; color:{MUTED};
  position:relative; z-index:2; }}
.dsa-step .lab {{ font-size:.76rem; margin-top:.3rem; color:{MUTED}; line-height:1.15; padding:0 2px; }}
.dsa-step .sec {{ font-size:.7rem; color:{MUTED}; }}
.dsa-step::before {{ content:""; position:absolute; top:14px; left:-50%; width:100%; height:2px; background:{LINE}; z-index:1; }}
.dsa-step:first-child::before {{ display:none; }}
.dsa-step.done .dot {{ background:{GREEN}; border-color:{GREEN}; color:#fff; }}
.dsa-step.done::before, .dsa-step.running::before, .dsa-step.failed::before {{ background:{GREEN}; }}
.dsa-step.running .dot {{ background:{BLUE}; border-color:{BLUE}; color:#fff; animation:dsapulse 1.3s infinite; }}
.dsa-step.running .lab {{ color:{INK}; font-weight:650; }}
.dsa-step.failed .dot {{ background:{VERM}; border-color:{VERM}; color:#fff; }}
.dsa-step.skipped .dot {{ background:{PANEL}; color:#9AA5B1; }}
@keyframes dsapulse {{ 0% {{ box-shadow:0 0 0 0 rgba(0,114,178,.5); }} 70% {{ box-shadow:0 0 0 9px rgba(0,114,178,0); }}
  100% {{ box-shadow:0 0 0 0 rgba(0,114,178,0); }} }}
[data-testid="stSidebar"] {{ background:{PANEL}; }}
[data-testid="stSidebar"] h2 {{ font-size:1.15rem; }}
[data-testid="stTabs"] button[role="tab"] {{ font-weight:600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ---- text safety -----------------------------------------------------------------------------------------------
def esc(x: Any) -> str:
    """HTML-escape anything that came from data or an LLM."""
    return html.escape("" if x is None else str(x), quote=True)


def plain(text: str | None) -> str:
    """Markdown-safe text: no math mode from ``$``, no accidental formatting from ``_`` / ``*`` in names."""
    if not text:
        return ""
    out = text.replace("\\", "\\\\")
    for ch in ("$", "*", "_", "`", "#", "<", ">", "|", "~", "[", "]"):
        out = out.replace(ch, "\\" + ch)
    return out


# ---- formatting (display only) ----------------------------------------------------------------------------------
def fmt(x: Any, nd: int = 4) -> str:
    """A number as the tool produced it, rounded for display. Large values get thousands separators."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if abs(x) >= 1000:
            return f"{x:,.1f}"
        return f"{x:.{nd}f}"
    return str(x)


def fmt_secs(s: float | None) -> str:
    if s is None:
        return "n/a"
    m, sec = divmod(int(round(s)), 60)
    return f"{m}m {sec:02d}s" if m else f"{sec}s"


def fmt_cost(c: float | None) -> str:
    return "n/a" if c is None else (f"${c:.3f}" if c >= 0.001 else f"${c:.4f}")


def metric_label(metric: str | None) -> str:
    return (metric or "score").replace("_", " ")


# ---- small HTML builders -----------------------------------------------------------------------------------------
def badge(text: str, fg: str, bg: str) -> str:
    return f'<span class="dsa-badge" style="color:{fg};background:{bg}">{esc(text)}</span>'


def severity_badge(sev: str) -> str:
    fg, bg = SEVERITY_STYLE.get(sev, SEVERITY_STYLE["info"])
    return badge(sev, fg, bg)


def kind_badge(kind: str) -> str:
    label, fg, bg = KIND_STYLE.get(kind, (kind.upper(), INK, "#DDE3EA"))
    return badge(label, fg, bg)


def pass_badge(passed: bool, critical: bool = False) -> str:
    if passed:
        return badge("pass", "#FFFFFF", GREEN)
    return badge(
        "FAIL" if critical else "caution", "#FFFFFF" if critical else INK, VERM if critical else ORANGE
    )


def chips(items: list[str]) -> str:
    return "".join(f'<span class="dsa-chip">{esc(i)}</span>' for i in items)


def html_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    widths: list[str] | None = None,
    selected: set[int] | None = None,
) -> str:
    """A wrapped, readable table. Cells are trusted HTML: callers escape user text with ``esc``."""
    head = "".join(
        f'<th style="width:{widths[i]}">{esc(h)}</th>' if widths else f"<th>{esc(h)}</th>"
        for i, h in enumerate(headers)
    )
    body = ""
    for i, r in enumerate(rows):
        cls = ' class="sel"' if selected and i in selected else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return f'<table class="dsa-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def kpi(label: str, value: str, sub: str = "", *, color: str | None = None) -> str:
    style = f' style="color:{color}"' if color else ""
    return (
        f'<div class="dsa-kpi"><div class="lab">{esc(label)}</div><div class="val"{style}>{esc(value)}</div>'
        f'<div class="sub">{esc(sub)}</div></div>'
    )


def callout(kind: str, body_html: str) -> None:
    st.markdown(f'<div class="dsa-callout {kind}">{body_html}</div>', unsafe_allow_html=True)


# ---- charts --------------------------------------------------------------------------------------------------------
def show_figure(
    fig: dict[str, Any] | None,
    *,
    key: str,
    height: int | None = None,
    empty: str = "Not available for this run.",
) -> None:
    """Render a Plotly figure that a tool produced (the palette and layout are the tool's own)."""
    if not fig:
        st.caption(empty)
        return
    figure = go.Figure(fig)
    figure.update_layout(title_font_size=13, margin_r=45)
    if height:
        figure.update_layout(height=height)
    st.plotly_chart(figure, width="stretch", theme=None, key=key, config={"displaylogo": False})


def base_layout(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        template="none",
        title={"text": title, "x": 0.01},
        height=height,
        margin={"l": 60, "r": 20, "t": 50 if title else 20, "b": 50},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "system-ui, Segoe UI, sans-serif", "size": 13, "color": INK},
        colorway=[BLUE, ORANGE, GREEN, PINK, SKY, VERM],
    )
    fig.update_xaxes(gridcolor="#E5E5E5", zerolinecolor="#E5E5E5", automargin=True)
    fig.update_yaxes(gridcolor="#E5E5E5", zerolinecolor="#E5E5E5", automargin=True)
    return fig


def stepper(stages: list[Any]) -> None:
    """The agent timeline: one circle per stage (done / running / failed / skipped / pending)."""
    icons = {"done": "✓", "failed": "✕", "skipped": "–", "running": "●", "pending": ""}
    parts = []
    for i, s in enumerate(stages):
        sec = (
            f'<div class="sec">{fmt_secs(s.seconds)}</div>'
            if s.status in ("done", "failed") and s.seconds
            else ""
        )
        dot = icons.get(s.status, "") or str(i + 1)
        parts.append(
            f'<div class="dsa-step {s.status}"><div class="dot">{dot}</div><div class="lab">{esc(s.label)}</div>{sec}</div>'
        )
    st.markdown(f'<div class="dsa-stepper">{"".join(parts)}</div>', unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="dsa-card" style="text-align:center;padding:2rem 1rem"><div style="font-size:1.1rem;font-weight:650">'
        f'{esc(title)}</div><div class="dsa-muted" style="margin-top:.4rem">{esc(body)}</div></div>',
        unsafe_allow_html=True,
    )
