import base64
from functools import lru_cache
from html import escape
from pathlib import Path
import re
import streamlit as st
from pipeline import ROOT

ASSETS = Path(__file__).with_name("assets")
GREEN = "#255D38"
INK = "#212529"
RUST = "#AD4924"
COLORS = {"Suite NN": GREEN, "RF10 NN": "#B47A2A"}
BANDS = {"Hard": RUST, "Medium": "#627887", "Easy": GREEN}
THRESHOLDS = "Hard · 30% or less　 /　 Medium · over 30% through 60%　 /　 Easy · above 60%"


def difficulty_slider(page):
    # Streamlit discards widgets when their page closes. Retain the range separately.
    state = st.session_state
    key = f"medium_{page}"
    default = (30, 60)

    def save():
        low, high = state[key]
        if low == high:
            low = min(low, 98)
            high = low + 1
            state[key] = (low, high)
        state["difficulty_range"] = (low, high)

    def reset():
        state[key] = state["difficulty_range"] = default

    left, right = st.columns([3, 1], vertical_alignment="center")
    low, high = left.slider("Medium difficulty range", 1, 99, step=1, format="%d%%",
                            key=key, on_change=save, value=state.get("difficulty_range", default))
    right.button("Reset to 30% and 60%", key=f"reset_{page}", on_click=reset)
    st.caption(f"Hard · {low}% or less　 /　 Medium · over {low}% through {high}%　 /　 Easy · above {high}%")
    return low / 100, high / 100


@lru_cache
def asset_url(filename):
    mime = {".png": "image/png", ".woff2": "font/woff2"}
    path = ASSETS / filename
    return f"data:{mime[path.suffix]};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


@lru_cache
def brand_css():
    css = (ASSETS / "brand.css").read_text(encoding="utf8")
    for filename in ("lora.woff2", "open-sans.woff2"):
        css = css.replace(filename, asset_url(filename))
    return css


def style():
    st.html("<style>" + brand_css() + (ASSETS / "app.css").read_text(encoding="utf8") + "</style>")


def hero(tag, title, body):
    st.html(f"""<div class="wuct-mast"><small>{escape(tag)}</small>
    <h1>{escape(title)}</h1><p>{escape(body)}</p></div>""")


def plot(fig, height=320, **kwargs):
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=14, color=INK, family="Open Sans, Arial, sans-serif"),
                      margin=dict(l=10, r=25, t=15, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      hoverlabel=dict(bgcolor="white", font_size=14))
    fig.update_xaxes(automargin=True, gridcolor="#DFE7E1")
    fig.update_yaxes(automargin=True, gridcolor="#DFE7E1")
    return st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False}, **kwargs)


def interpretations(model):
    source = (ROOT / "model/shap_report.md").read_text(encoding="utf-8")
    section = source.split("## " + model + " ·")[1].split("## ")[0]
    return re.findall(r'\| \d+ \| \[(.*?)\]\(.*? "(\w+)"\) \| ([\d.]+) \| (.*?) \| (.*?) \|', section)
