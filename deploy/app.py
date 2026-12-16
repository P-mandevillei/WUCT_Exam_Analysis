"""Run from the repository root with uv run streamlit run deploy/app.py."""
import streamlit as st
from design import style

st.set_page_config(page_title="WUCT · Question difficulty", page_icon="⚗️", layout="wide")
style()
page = st.navigation([
    st.Page("study.py", title="Study results", icon=":material/insights:", default=True),
    st.Page("suite.py", title="Suite NN", icon=":material/science:", url_path="suite"),
    st.Page("rf10.py", title="RF10 NN", icon=":material/bolt:", url_path="rf10"),
    st.Page("https://wuct-exam-review.streamlit.app/", title="Score Review")
], position="top")
page.run()
