"""Streamlit dashboard for reviewing benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Clinical Summary Audit", layout="wide")
st.title("Clinical Summary Information-Loss Audit")
st.caption("Prototype research dashboard — checklist coverage, not a clinical safety decision tool.")

report_path = Path("results/audit_report.json")
if not report_path.exists():
    st.warning("No report found. Run `make demo` first.")
    st.stop()

report = json.loads(report_path.read_text())
rows = []
for model, result in report["model_scores"].items():
    row = {"model": model, "overall_coverage": result["overall_information_coverage"]}
    row.update(result["category_scores"])
    rows.append(row)

scores = pd.DataFrame(rows).fillna(0).sort_values("overall_coverage", ascending=False)
st.subheader("Model leaderboard")
st.dataframe(scores, use_container_width=True, hide_index=True)

if not scores.empty:
    st.bar_chart(scores.set_index("model")["overall_coverage"])

st.subheader("Case-level audit")
outputs = report["per_output"]
labels = [f"{item['model']} — {item['case_id']}" for item in outputs]
selection = st.selectbox("Select a generated summary", range(len(outputs)), format_func=lambda index: labels[index])
item = outputs[selection]

left, right = st.columns(2)
with left:
    st.markdown("#### Generated summary")
    st.code(item["summary"], language=None)
with right:
    st.markdown("#### Required fact checklist")
    checks = pd.DataFrame(item["checks"])[["category", "label", "present"]]
    st.dataframe(checks, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Error taxonomy")

annotations_path = Path("results/error_annotations.json")
if not annotations_path.exists():
    st.info("No error annotations yet. Run `python src/annotate_errors.py` first.")
else:
    REAL_ERROR_CODES = {"OMIT", "VAL", "NEG", "PARA", "HALL", "MISPLACE", "FMT", "TERM", "CONTRA"}

    annotations = json.loads(annotations_path.read_text())
    errors_df = pd.DataFrame([a for a in annotations if a["error_type"] in REAL_ERROR_CODES])
    ok_count = sum(1 for a in annotations if a["error_type"] == "OK")
    skip_count = sum(1 for a in annotations if a["error_type"] == "SKIP")

    st.caption(
        f"{len(annotations)} facts reviewed — {len(errors_df)} genuine errors, "
        f"{ok_count} checker-was-wrong, {skip_count} skipped."
    )

    if errors_df.empty:
        st.info("No genuine errors annotated yet.")
    else:
        tab1, tab2 = st.tabs(["By model", "By category"])

        with tab1:
            by_model = (
                errors_df.groupby(["model", "error_type"]).size().unstack(fill_value=0)
            )
            st.dataframe(by_model, use_container_width=True)
            st.bar_chart(by_model)

        with tab2:
            by_category = (
                errors_df.groupby(["category", "error_type"]).size().unstack(fill_value=0)
            )
            st.dataframe(by_category, use_container_width=True)
            st.bar_chart(by_category)

        with st.expander("Raw annotations"):
            st.dataframe(errors_df, use_container_width=True, hide_index=True)
