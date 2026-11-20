"""Present two live model predictions on fixed, judged ESCI examples."""

from html import escape
from pathlib import Path

import streamlit as st
from ranking_core import ARMS, load_demo, rank_case, read_demo_data

ROOT = Path(__file__).resolve().parent
LEXICAL, HYBRID = ARMS
LABEL_STYLES = {
    "Exact": "exact",
    "Substitute": "substitute",
    "Complement": "complement",
    "Irrelevant": "irrelevant",
}

st.set_page_config(page_title="Adaptive Product Ranking", layout="wide")


@st.cache_resource(show_spinner=False)
def demo_data():
    """Keep the small, read-only benchmark data available across reruns."""
    return read_demo_data(ROOT)


@st.cache_resource(show_spinner="Loading ranking models…")
def demo_resources():
    """Share the validated trees and inputs across page reruns."""
    return load_demo(ROOT, data=demo_data())


def render_intro(study):
    """Use the recorded study scores to draw bars on the full NDCG scale."""
    bars = []
    for name, tone in ((LEXICAL, "lexical"), (HYBRID, "hybrid")):
        value = study["scores"][name]["ndcg"]
        bars.append(
            f"""
            <div class="study-bar {tone}">
                <div><span>{escape(name)}</span><strong>{value:.4f}</strong></div>
                <div class="study-track" aria-hidden="true">
                    <span style="width: {value:.2%}"></span>
                </div>
            </div>
            """
        )

    # Style-only calls go to Streamlit's separate event container. Keep the
    # first visible markup in the same element as its CSS to avoid a flash.
    stylesheet = (ROOT / "demo.css").read_text(encoding="utf-8")
    st.html(
        f"""
        <style>{stylesheet}</style>
        <header class="rank-hero">
            <div class="hero-copy">
                <h1>Adaptive Product Ranking</h1>
                <p>See how lexical matching and MiniLM reorder the same products for a held-out shopping query.</p>
                <a href="#compare-two-rankers">Explore the rankings</a>
            </div>
            <div class="hero-study">
                <h2>Held-out performance</h2>
                <p>Mean NDCG@10 over {study["queries"]:,} ESCI queries</p>
                {"".join(bars)}
                <div class="study-scale" aria-hidden="true"><span>0</span><span>0.5</span><span>1</span></div>
            </div>
        </header>
        """
    )


def judgment_badge(judgment):
    """Keep the ground-truth label visible even without its color."""
    return f'<span class="judgment {LABEL_STYLES[judgment]}">{escape(judgment)}</span>'


def rank_change(previous, current):
    """Express movement from the lexical order to the hybrid order."""
    distance = previous - current
    if distance > 0:
        return f'<span class="movement gain">Up {distance}</span>'
    if distance < 0:
        return f'<span class="movement loss">Down {-distance}</span>'
    return '<span class="movement">Same rank</span>'


def result_lane(name, description, rows, ndcg, tone, lexical_positions):
    """Build one model's podium. Join by product ID because titles can repeat."""
    items = []
    for row in rows[:3]:
        title = escape(row["Product"])
        # Full titles remain in the candidate table, including on narrow screens.
        change = ""
        if tone == "hybrid":
            change = rank_change(lexical_positions[row["Product ID"]], row["Rank"])
        items.append(
            f"""
            <li class="podium-row">
                <span class="rank-number" aria-hidden="true">{row["Rank"]:02d}</span>
                <div>
                    <p class="product-title">{title}</p>
                    <div class="product-meta">{judgment_badge(row["ESCI judgment"])}{change}</div>
                </div>
            </li>
            """
        )
    return f"""
        <section class="rank-lane {tone}" aria-label="{escape(name)}">
            <div class="lane-head">
                <div><h3>{escape(name)}</h3><p>{description}</p></div>
                <div class="lane-score"><strong>{ndcg:.3f}</strong><span>NDCG@10</span></div>
            </div>
            <ol class="podium-list">{"".join(items)}</ol>
        </section>
    """


def render_comparison(case, lexical, hybrid, lexical_ndcg, hybrid_ndcg, animate):
    """Show the per-query result, including losses and an unchanged first item."""
    delta = hybrid_ndcg - lexical_ndcg
    display_delta = round(delta, 3)
    if display_delta > 0:
        summary = f"Hybrid gained {display_delta:.3f} NDCG@10"
        tone = "gain"
    elif display_delta < 0:
        summary = f"Hybrid lost {-display_delta:.3f} NDCG@10"
        tone = "loss"
    else:
        summary = "Scores tied at three decimal places"
        tone = "neutral"

    first_changed = lexical[0]["Product ID"] != hybrid[0]["Product ID"]
    first_note = "First product changed" if first_changed else "Same first product"
    lexical_positions = {row["Product ID"]: row["Rank"] for row in lexical}
    left = result_lane(
        LEXICAL, "Word overlap and text similarity", lexical, lexical_ndcg,
        "lexical", lexical_positions,
    )
    right = result_lane(
        HYBRID, "Lexical features plus semantic title similarity", hybrid, hybrid_ndcg,
        "hybrid", lexical_positions,
    )
    motion_class = "reveal" if animate else ""

    st.html(
        f"""
        <div class="rank-comparison {motion_class}">
            <div class="outcome {tone}" role="status">
                <div>
                    <strong>{summary}</strong>
                    <span>“{escape(case["query"])}”</span>
                </div>
                <p>{first_note} · {len(lexical)} identical candidates</p>
            </div>
            <div class="rank-lanes">{left}{right}</div>
        </div>
        """
    )


def render_candidates(lexical, hybrid):
    """Align full product rows by ID so every movement can be audited."""
    lexical_positions = {row["Product ID"]: row["Rank"] for row in lexical}
    rows = []
    for row in hybrid:
        previous = lexical_positions[row["Product ID"]]
        current = row["Rank"]
        rows.append(
            f"""
            <tr>
                <th scope="row">{escape(row["Product"])}</th>
                <td>{judgment_badge(row["ESCI judgment"])}</td>
                <td>{previous}</td><td>{current}</td>
                <td>{rank_change(previous, current)}</td>
            </tr>
            """
        )
    st.html(
        f"""
        <div class="rank-table-scroll" tabindex="0" role="region" aria-label="Full candidate rankings">
            <table class="rank-table">
                <thead><tr>
                    <th scope="col">Product</th><th scope="col">ESCI judgment</th>
                    <th scope="col">Lexical rank</th><th scope="col">Hybrid rank</th>
                    <th scope="col">Movement</th>
                </tr></thead>
                <tbody>{"".join(rows)}</tbody>
            </table>
        </div>
        """
    )


def render_evidence(study):
    """Keep aggregate evidence separate from the selected example's score."""
    lexical = study["scores"][LEXICAL]
    hybrid = study["scores"][HYBRID]
    st.html(
        f"""
        <section class="evidence">
            <div>
                <h2>What changed across the test set?</h2>
                <p>On {study["queries"]:,} held-out queries, we compared the same judged candidate
                list for each query. NDCG@10 rewards relevant results near the top.</p>
            </div>
            <div class="evidence-stat">
                <strong>{lexical["first_bad"]:.2%} <span aria-hidden="true">→</span>
                    <span class="sr-only">to</span> {hybrid["first_bad"]:.2%}</strong>
                <p>Queries with a complement or irrelevant product ranked first</p>
            </div>
        </section>
        """
    )


try:
    study = demo_data()["study"]
    render_intro(study)
except (KeyError, OSError, ValueError, RuntimeError):
    st.title("Adaptive Product Ranking")
    st.error("The benchmark data could not load. Refresh the page or check the deployment files.")
    st.stop()

try:
    cases, models, _ = demo_resources()
except (KeyError, OSError, ValueError, RuntimeError):
    st.error("The ranking models could not load. Refresh the page or check the deployment logs.")
    st.stop()

st.header("Compare two rankers", anchor="compare-two-rankers")
with st.form("compare", border=False):
    controls, action = st.columns([3, 1], vertical_alignment="bottom")
    with controls:
        choice = st.selectbox("Held-out shopping query", [case["query"] for case in cases])
    with action:
        submitted = st.form_submit_button("Compare rankings", type="primary", width="stretch")

# A form edits the selection locally until submission. Keep showing the last
# comparison if another widget reruns the page without a new submission.
if submitted or "compared_query" not in st.session_state:
    st.session_state.compared_query = choice
case = next(case for case in cases if case["query"] == st.session_state.compared_query)

try:
    lexical, lexical_metrics = rank_case(case, models[LEXICAL])
    hybrid, hybrid_metrics = rank_case(case, models[HYBRID])
except (ValueError, RuntimeError):
    st.error("The comparison could not finish. Select a query and try again.")
else:
    render_comparison(
        case, lexical, hybrid, lexical_metrics["ndcg@10"], hybrid_metrics["ndcg@10"], submitted
    )
    with st.expander(f"Inspect all {len(lexical)} candidates"):
        render_candidates(lexical, hybrid)

render_evidence(study)

with st.expander("How the demo works"):
    st.write(
        "Both trained LightGBM models score the selected query's candidates when the comparison "
        "runs. The demo ships four fixed candidate lists with precomputed lexical features and "
        "MiniLM title similarities. The ESCI judgments are human annotations used for evaluation."
    )
    st.write(
        "The same reranking step could run after VoiceCart’s retrieval and eligibility checks. "
        "VoiceCart would supply the candidate list and use the returned order to present the "
        "original products. The VoiceCart adapter is proposed."
    )
    st.markdown(
        "[Project and evaluation](https://github.com/LakshayKapur06/Product-Ranker) · "
        "[Amazon Science ESCI](https://github.com/amazon-science/esci-data)"
    )
