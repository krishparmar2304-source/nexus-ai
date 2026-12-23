"""Page 6: AI recommendations."""
from __future__ import annotations

import streamlit as st

from dashboard import common, datasets
from src.recommendations.engine import SEVERITIES


def render() -> None:
    d = common.require()
    common.header("AI recommendations", d)
    datasets.product_rule()
    _, _, recs = common.plans()
    if recs.empty:
        st.success("No recommendations: everything looks healthy.")
        return

    common.metric_row([(s, str(int((recs["severity"] == s).sum()))) for s in SEVERITIES])

    a, b, c = st.columns(3)
    severity = a.multiselect("Severity", SEVERITIES, default=["Critical", "High"], key="rec_severity")
    kinds = b.multiselect("Type", sorted(recs["type"].unique()), placeholder="All types", key="rec_type")
    cats = c.multiselect("Category", d.categories, placeholder="All categories", key="rec_category")
    shown = recs
    if severity:
        shown = shown[shown["severity"].isin(severity)]
    if kinds:
        shown = shown[shown["type"].isin(kinds)]
    if cats:
        shown = shown[shown["category"].isin(cats)]

    st.caption(f"Showing {len(shown)} of {len(recs)}, most severe first, then by money involved. "
               "**ML forecast** means a model prediction. **Business rule** means a fixed rule on "
               "recorded data. **ML forecast + rule** means a fixed rule applied to a prediction.")
    if shown.empty:
        st.info("No recommendations match these filters.")
    for i, r in enumerate(shown.itertuples()):
        common.recommendation_card(r, f"rec_{i}")

    table = recs.assign(metrics=recs["metrics"].map(
        lambda m: "; ".join(f"{k}: {v}" for k, v in m.items())))
    common.download(table, "recommendations", "Download all as CSV")
