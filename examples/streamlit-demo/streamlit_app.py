"""Show both fitted rankers making fresh predictions on packaged ESCI features."""

from pathlib import Path

import streamlit as st
from ranking_core import load_demo, rank_case

st.set_page_config(page_title="Adaptive Product Ranking", layout="wide")


@st.cache_resource
def demo_resources():
    """Keep the small, read-only model bundle available across reruns."""
    return load_demo(Path(__file__).resolve().parent)


st.title("Adaptive Product Ranking")
st.write("Compare two trained rankers on the same held-out shopping query and product candidates.")

try:
    cases, models, study = demo_resources()
except (OSError, ValueError, RuntimeError):
    st.error(
        "The demo could not load its model and data files. Check the deployment files and logs."
    )
    st.stop()

with st.form("compare", border=False):
    choice = st.selectbox("Held-out shopping query", [case["query"] for case in cases])
    st.form_submit_button("Compare rankings", type="primary")

case = next(case for case in cases if case["query"] == choice)
st.caption(f"{len(case['candidates'])} judged candidates · identical inputs for both rankers")
columns = st.columns(2)
for column, (name, model) in zip(columns, models.items(), strict=True):
    with column:
        st.subheader(name)
        ranked, metrics = rank_case(case, model)
        st.metric("Query NDCG@10", f"{metrics['ndcg@10']:.3f}")
        st.dataframe(ranked, hide_index=True, width="stretch", height=340)

st.subheader(f"Results across {study['queries']:,} ESCI queries")
st.dataframe(
    [
        {
            "Model": name,
            "NDCG@10": f"{score['ndcg']:.3f}",
            "First-result errors": f"{score['first_bad']:.2%}",
        }
        for name, score in study["scores"].items()
    ],
    hide_index=True,
    width="stretch",
)
with st.expander("How this demo works"):
    st.write(
        "Both LightGBM rankers calculate scores when you run a comparison. "
        "The lexical inputs and MiniLM title similarities were computed before export for these fixed queries. "
        "The candidate pool is provided by the benchmark. The app reorders that pool."
    )
    st.write(
        "NDCG@10 gives more weight to highly relevant products near the top. "
        "First-result errors count an irrelevant product or related accessory placed first. "
        "The labels displayed beside products are human relevance judgments."
    )
    st.markdown(
        "[Amazon Science ESCI](https://github.com/amazon-science/esci-data) · [Benchmark paper](https://arxiv.org/abs/2206.06588)"
    )
