"""Local, offline Streamlit dashboard for scoring analysis and human review."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_data import decode_json_field, load_dashboard_data  # noqa: E402
from src.reviewer_feedback import append_feedback  # noqa: E402

st.set_page_config(page_title="AtomicAds Contextual Intelligence", page_icon="🏠", layout="wide")


@st.cache_data(show_spinner=False)
def get_dashboard_data(output_directory: str) -> dict:
    """Cache local CSV reads for the current dashboard session."""
    return load_dashboard_data(output_directory)


def _band_figure(frame: pd.DataFrame) -> go.Figure:
    rows = []
    for dataset, selected in (("Matches", frame[frame["dataset"] == "matches"]),
                              ("Misses", frame[frame["dataset"] == "misses"])):
        counts = selected["classification"].value_counts()
        for band in ("Relevant", "Needs review", "Not relevant"):
            rows.append({"Dataset": dataset, "Classification": band, "URLs": int(counts.get(band, 0))})
    return px.bar(pd.DataFrame(rows), x="Dataset", y="URLs", color="Classification", barmode="group",
                  color_discrete_map={"Relevant": "#14804a", "Needs review": "#d18b00", "Not relevant": "#b43c47"})


def _render_overview(data: dict) -> None:
    st.title("Contextual Targeting Intelligence")
    st.caption("Offline review workspace · baseline rules and experimental scores are shown separately")
    baseline = data["baseline"]
    recs = data["recommendations"]
    crawl = data["crawl_audit"]
    cols = st.columns(4)
    cols[0].metric("Match URLs", f"{len(data['matches']):,}")
    cols[1].metric("Miss URLs", f"{len(data['misses']):,}")
    cols[2].metric("Recommendations", f"{len(recs):,}")
    cols[3].metric("Feedback records", f"{len(data['feedback']):,}")
    st.subheader("Baseline classification mix")
    st.plotly_chart(_band_figure(baseline), width="stretch")
    score_distribution = px.histogram(
        baseline, x="score", color="dataset", nbins=50, barmode="overlay", opacity=0.65,
        labels={"score": "Baseline relevance score", "dataset": "Log"},
        title="Baseline score distribution: matched and missed URLs",
    )
    st.plotly_chart(score_distribution, width="stretch")
    st.subheader("Recommendations")
    if recs.empty:
        st.info("No recommendations are present in the saved output.")
    else:
        action_counts = recs["action"].value_counts().rename_axis("Action").reset_index(name="Count")
        st.plotly_chart(px.bar(action_counts, x="Action", y="Count", color="Action"), width="stretch")
        st.dataframe(recs, width="stretch", hide_index=True)
    if not crawl.empty and "crawl_status" in crawl:
        st.caption("Saved crawl audit status counts")
        st.dataframe(crawl["crawl_status"].value_counts().rename_axis("Status").reset_index(name="URLs"),
                     width="stretch", hide_index=True)
    st.info("The dashboard reads local output files. It never starts the crawler or sends HTTP requests.")


def _render_scoring(data: dict) -> None:
    st.title("Baseline vs experimental scoring")
    comparison = data["comparison"]
    if comparison.empty:
        st.warning("No experimental score file is available. Run the optional scorer first.")
        return
    threshold = st.slider("Minimum point difference to flag", 0, 50, 15)
    shown = comparison.copy()
    shown["flagged"] = shown["classification_disagreement"] | shown["score_delta"].abs().ge(threshold)
    left, right = st.columns(2)
    left.metric("URLs compared", f"{len(shown):,}")
    right.metric("Flagged disagreements", f"{int(shown['flagged'].sum()):,}")
    scatter = px.scatter(
        shown.sample(min(len(shown), 5000), random_state=7),
        x="baseline_score", y="experimental_score", color="dataset",
        hover_data=["url", "score_delta", "baseline_classification", "experimental_classification"],
        labels={"baseline_score": "Baseline score", "experimental_score": "Experimental score"},
        title="Experimental score compared with unchanged baseline",
    )
    scatter.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line={"dash": "dash", "color": "gray"})
    st.plotly_chart(scatter, width="stretch")
    st.caption("The diagonal marks equal scores. A difference is not evidence that either engine is more accurate.")
    st.subheader("Score distributions")
    distribution = shown.melt(
        id_vars=["dataset"], value_vars=["baseline_score", "experimental_score"],
        var_name="Engine", value_name="Score",
    )
    st.plotly_chart(px.histogram(distribution, x="Score", color="Engine", facet_col="dataset",
                                  barmode="overlay", opacity=0.65, nbins=50), width="stretch")
    st.subheader("URLs where engines disagree")
    flagged = shown[shown["flagged"]].copy()
    if flagged.empty:
        st.info("No URLs meet the selected disagreement rule.")
    else:
        columns = ["dataset", "url", "baseline_score", "experimental_score", "score_delta",
                   "baseline_classification", "experimental_classification", "disagreement_reason"]
        st.dataframe(flagged[columns].sort_values("score_delta", key=lambda s: s.abs(), ascending=False),
                     width="stretch", hide_index=True)


def _render_match_miss_analysis(data: dict) -> None:
    st.title("Match and miss analysis")
    dataset = st.radio("Dataset", ["matches", "misses"], horizontal=True, key="analysis_dataset")
    rows = data[dataset]
    classifications = st.multiselect(
        "Classification", ["Relevant", "Needs review", "Not relevant"],
        default=["Relevant", "Needs review", "Not relevant"],
    )
    query = st.text_input("URL contains", key="analysis_query").casefold()
    filtered = rows[rows["classification"].isin(classifications)]
    if query:
        filtered = filtered[filtered["url"].str.casefold().str.contains(query, regex=False)]
    page_size = st.select_slider("Rows per page", options=[25, 50, 100, 250], value=50)
    page_count = max(1, (len(filtered) + page_size - 1) // page_size)
    page_number = st.number_input("Page", min_value=1, max_value=page_count, value=1)
    start = (int(page_number) - 1) * page_size
    visible_columns = ["row_index", "url", "score", "classification", "scored_from", "confidence_level"]
    if dataset == "matches":
        visible_columns.insert(5, "matched_target")
    visible_columns.append("reason")
    st.caption(f"Showing {min(start + 1, len(filtered)):,}–{min(start + page_size, len(filtered)):,} of {len(filtered):,} URLs")
    st.dataframe(filtered.iloc[start:start + page_size][visible_columns], width="stretch", hide_index=True)


def _render_explainability(data: dict) -> None:
    st.title("Explainable evidence")
    baseline = data["baseline"]
    dataset = st.radio("Dataset", ["matches", "misses"], horizontal=True, key="xai_dataset")
    source = baseline[baseline["dataset"] == dataset]
    search = st.text_input("Filter URL", key="xai_url_filter").casefold()
    if search:
        source = source[source["url"].str.casefold().str.contains(search, regex=False)]
    if source.empty:
        st.info("No URL matches the filter.")
        return
    labels = [f"{row.row_index}: {row.url}" for row in source.itertuples()]
    chosen = st.selectbox("URL", labels, key="xai_url")
    row_number = int(chosen.split(":", 1)[0])
    row = source[source["row_index"] == str(row_number)].iloc[0]
    cols = st.columns(4)
    cols[0].metric("Baseline score", int(row["score"]))
    cols[1].metric("Classification", row["classification"])
    cols[2].metric("Evidence strength", row["confidence_level"])
    cols[3].metric("Evidence source", row["evidence_source"])
    st.write(f"**Domain:** {row['domain']}  ·  **Path:** `{row['path']}`")
    st.write(f"**Explanation:** {row['explanation']}")
    st.caption("Evidence strength describes how much evidence is available. It is not a probability.")
    st.write("**Positive signals**")
    st.json(decode_json_field(row["positive_signals"]))
    st.write("**Negative signals**")
    st.json(decode_json_field(row["negative_signals"]))
    signal_details = decode_json_field(row["signal_contributions"])
    contribution_rows = []
    for source_name, detail in signal_details.items():
        if not isinstance(detail, dict):
            continue
        for topic, points in detail.get("positive_contributions", {}).items():
            contribution_rows.append({"Evidence source": source_name, "Signal": topic, "Points": int(points)})
        for topic, points in detail.get("negative_deductions", {}).items():
            contribution_rows.append({"Evidence source": source_name, "Signal": topic, "Points": -int(points)})
    if contribution_rows:
        contributions = pd.DataFrame(contribution_rows)
        st.plotly_chart(px.bar(contributions, x="Signal", y="Points", color="Evidence source",
                               title="Recorded positive contributions and negative deductions"),
                        width="stretch")
    confidence_data = baseline.groupby(["dataset", "confidence_level"]).size().reset_index(name="URLs")
    st.subheader("Evidence-strength distribution")
    st.plotly_chart(px.bar(confidence_data, x="dataset", y="URLs", color="confidence_level",
                           barmode="group", category_orders={"confidence_level": ["Low", "Medium", "High"]}),
                    width="stretch")


def _render_review(data: dict, output_directory: str) -> None:
    st.title("Human review")
    comparison = data["comparison"]
    if comparison.empty:
        st.warning("Experimental scores are required for this reviewer form. Run the optional scorer first.")
        return
    choice_rows = comparison.sort_values(["is_disagreement", "absolute_score_delta"], ascending=False)
    labels = [f"{r.dataset} · row {r.row_index} · {r.url}" for r in choice_rows.itertuples()]
    selected_label = st.selectbox("Select URL to review", labels, key="review_url")
    idx = labels.index(selected_label)
    item = choice_rows.iloc[idx]
    st.write(f"**Baseline:** {item['baseline_score']} · {item['baseline_classification']}")
    st.write(f"**Experimental:** {item['experimental_score']} · {item['experimental_classification']}")
    st.write(f"**Evidence strength:** {item['confidence_level']} (not a probability)")
    st.write(f"**Baseline explanation:** {item['baseline_reason']}")
    st.write(f"**Experimental explanation:** {item['reason']}")
    with st.form("review_submission", clear_on_submit=True):
        reviewer = st.text_input("Reviewer name")
        decision = st.selectbox("Decision", ["approve", "reject", "further_review"])
        correction = st.selectbox(
            "Corrected classification (optional)",
            ["No override", "Relevant", "Needs review", "Not relevant"],
        )
        comment = st.text_area("Comment")
        submitted = st.form_submit_button("Append review to ledger")
    if submitted:
        try:
            append_feedback(
                Path(output_directory) / "reviewer_feedback.csv",
                reviewer=reviewer,
                dataset=str(item["dataset"]),
                row_index=int(item["row_index"]),
                url=str(item["url"]),
                baseline_score=int(item["baseline_score"]),
                experimental_score=int(item["experimental_score"]),
                suggested_classification=str(item["baseline_classification"]),
                decision=decision,
                corrected_classification="" if correction == "No override" else correction,
                comment=comment,
            )
        except (TypeError, ValueError, OSError) as error:
            st.error(f"Feedback was not saved: {error}")
        else:
            st.cache_data.clear()
            st.success("Review appended. Earlier decisions remain in the ledger.")
            st.rerun()
    st.subheader("Feedback history")
    if data["feedback"].empty:
        st.info("No reviewer decisions have been recorded yet.")
    else:
        st.dataframe(data["feedback"].sort_values("timestamp_utc", ascending=False),
                     width="stretch", hide_index=True)


def main() -> None:
    st.sidebar.title("AtomicAds")
    st.sidebar.caption("Local files only · no crawling")
    output_directory = st.sidebar.text_input("Outputs folder", str(PROJECT_ROOT / "outputs"))
    try:
        data = get_dashboard_data(output_directory)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load saved project outputs: {error}")
        st.stop()
    page = st.sidebar.radio(
        "Navigate", ["Overview", "Match & miss", "Score comparison", "Explainability", "Review & history"]
    )
    if page == "Overview":
        _render_overview(data)
    elif page == "Score comparison":
        _render_scoring(data)
    elif page == "Match & miss":
        _render_match_miss_analysis(data)
    elif page == "Explainability":
        _render_explainability(data)
    else:
        _render_review(data, output_directory)


if __name__ == "__main__":
    main()
