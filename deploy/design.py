import re
import streamlit as st
from pipeline import ROOT

TEAL = "#00766F"
INDIGO = "#5652B2"
INK = "#18364A"
RUST = "#B84E32"
COLORS = {"Suite NN": TEAL, "RF10 NN": INDIGO}
BANDS = {"Hard": RUST, "Medium": "#486888", "Easy": TEAL}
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


def style():
    st.html("""
    <style>
    .stApp {background:#F6F8FA; color:#18364A}
    [data-testid=stHeader] {background:#fff; border-bottom:1px solid #DFE6EC}
    [data-testid=stMainBlockContainer] {max-width:1200px; padding-top:5.7rem; padding-bottom:5rem}
    [data-testid=stVerticalBlockBorderWrapper] {background:white; border-color:#DFE6EC; border-radius:16px}
    [data-testid=stMetricValue] {font-variant-numeric:tabular-nums; font-weight:600}
    [data-testid=stCaptionContainer] p {color:#4C6374; font-size:.91rem}
    .stApp h2,.stApp h3 {color:#18364A; letter-spacing:-.025em; padding-top:.25rem}
    .stApp h2 {font-size:1.55rem}
    .stApp h3 {font-size:1.17rem}
    .stApp button[kind=primary] {background:#006B64; border-color:#006B64; color:white}
    .mast {position:relative; background:#10374A; color:#fff; border-radius:18px; overflow:hidden;
           padding:clamp(1.4rem,3.2vw,2.7rem); margin-bottom:.4rem}
    .mast h1 {font:normal clamp(2rem,4vw,3.25rem)/1.1 Georgia,serif; color:white;
              padding:.7rem 0; letter-spacing:-.035em}
    .mast p {font-size:1.06rem; color:#D6E9EF; max-width:43rem; line-height:1.5; margin:0}
    .mast article {position:relative; width:79%; z-index:1}
    .mast small {font-size:.87rem; color:#90E4D1; letter-spacing:.12em; font-weight:700}
    .mast svg {position:absolute; right:-24px; top:50%; transform:translateY(-50%); width:28%; height:auto}
    @media(max-width:760px){.mast article{width:100%}.mast svg{opacity:.16;width:52%}}
    </style>""")


def hero(tag, title, body):
    st.html(f"""<div class="mast"><article><small>WUCT　 /　 {tag}</small>
    <h1>{title}</h1><p>{body}</p></article>
    <svg viewBox="0 0 320 260" aria-hidden="true" fill="none">
    <g stroke="#6ED0C1" stroke-width="2">
    <path d="M45 155l46-27 46 27v53l-46 27-46-27z M91 128V75l46-27 46 27v53l-46 27
    M183 75l46-27 46 27v53l-46 27-46-27 M229 155v53l46 27 46-27 M275 75l46-27"/>
    <path d="M100 81l37-22m37 22v41m-37 22-37-22M54 161v41m37 22 37-22m110-143 28 17" opacity=".6"/>
    </g><g fill="#9DE7D7"><circle cx="91" cy="128" r="7"/><circle cx="229" cy="155" r="8"/>
    <circle cx="275" cy="75" r="6"/></g><g fill="#FFBD80"><circle cx="45" cy="208" r="7"/>
    <circle cx="183" cy="75" r="9"/><circle cx="275" cy="235" r="8"/></g></svg></div>""")


def plot(fig, height=320, **kwargs):
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=14, color=INK),
                      margin=dict(l=10, r=25, t=15, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      hoverlabel=dict(bgcolor="white", font_size=14))
    fig.update_xaxes(automargin=True, gridcolor="#E1E9EF")
    fig.update_yaxes(automargin=True, gridcolor="#E1E9EF")
    return st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False}, **kwargs)


def interpretations(model):
    source = (ROOT / "model/shap_report.md").read_text(encoding="utf-8")
    section = source.split("## " + model + " ·")[1].split("## ")[0]
    return re.findall(r'\| \d+ \| \[(.*?)\]\(.*? "(\w+)"\) \| ([\d.]+) \| (.*?) \| (.*?) \|', section)
