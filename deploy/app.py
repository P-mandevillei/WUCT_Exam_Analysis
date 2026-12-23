"""Run from the repository root with uv run streamlit run deploy/app.py."""
import streamlit as st
from design import ASSETS, style

st.set_page_config(page_title="WUCT · Question difficulty", page_icon=str(ASSETS / "wuct.png"), layout="wide")
st.logo(str(ASSETS / "wuct.png"), size="large", link="https://wuctwustl.org/index.html")
style()
page = st.navigation([
    st.Page("study.py", title="Study results", default=True),
    st.Page("suite.py", title="Suite NN", url_path="suite"),
    st.Page("rf10.py", title="RF10 NN", url_path="rf10"),
    st.Page("https://wuct-exam-review.streamlit.app/", title="Score Review")
], position="top")
page.run()
