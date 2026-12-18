"""Collusion & Entity Overlap Explorer component."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import COLLUSION_ATTRS
from src.labels import label_for
from src.network import (
    TAG_COLUMNS,
    build_network_figure,
    build_overlap_graph,
    combine_network_claims,
)


@st.cache_data(show_spinner=False)
def _cached_graph(
    queue_df: pd.DataFrame,
    submitted_json: str,
    source: str,
    attributes: tuple[str, ...],
    min_shared: int,
    max_claims: int,
):
    """Cache graph build for identical inputs."""
    import json

    submitted_df = pd.DataFrame(json.loads(submitted_json)) if submitted_json else pd.DataFrame()
    claims = combine_network_claims(
        queue_df=queue_df,
        submitted_df=submitted_df,
        attributes=list(attributes),
        include_queue=source in ("Queue (top flagged)", "Combined"),
        include_submitted=source in ("Submitted claims", "Combined"),
        max_queue=max_claims,
    )
    result = build_overlap_graph(
        claims,
        attributes=list(attributes),
        tag_columns=TAG_COLUMNS,
        min_shared=min_shared,
        max_nodes=max_claims,
    )
    return result


def render_network_tab(queue_df: pd.DataFrame, submitted_df: pd.DataFrame, stamp: float = 0.0) -> None:
    """Render the collusion / entity overlap explorer."""
    st.caption(
        "Links claims that share matching details or entity tags (claimant, garage, witness, policy reference). "
        "Clusters and repeated patterns are shown for investigator review."
    )

    c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
    source = c1.radio(
        "Claims source",
        options=["Combined", "Queue (top flagged)", "Submitted claims"],
        index=0,
    )
    min_shared = c2.slider(
        "Minimum shared attributes to link",
        min_value=1,
        max_value=5,
        value=2,
        step=1,
        help="Higher = fewer, stronger links. Shared tags (claimant/garage/witness) count as attributes.",
    )
    max_claims = c3.slider(
        "Max claims analyzed",
        min_value=20,
        max_value=120,
        value=60,
        step=10,
    )

    selected_attrs = st.multiselect(
        "Link attributes",
        options=COLLUSION_ATTRS,
        default=COLLUSION_ATTRS,
        help="Entity tags (claimant, garage, witness, policy ref) from submitted claims are always included.",
    )

    has_submitted = submitted_df is not None and not submitted_df.empty
    if source in ("Submitted claims", "Combined") and not has_submitted:
        st.info(
            "No submitted claims yet. Submit claims from the **Live Intake & What-If Simulator** "
            "with entity tags to include them here — queue claims are analyzed below."
        )
        if source == "Submitted claims":
            return

    submitted_json = (
        submitted_df[["claim_ref", "risk_score", "priority_band", "payload"]].to_json(orient="records")
        if has_submitted and "payload" in submitted_df.columns
        else ""
    )
    queue_small = queue_df.copy()

    with st.spinner("Building overlap graph…"):
        result = _cached_graph(
            queue_small,
            submitted_json,
            source,
            tuple(selected_attrs),
            min_shared,
            max_claims,
        )

    summary = result["summary"]
    if summary["n_claims"] == 0:
        st.warning("No claims available for network analysis.")
        return

    m = st.columns(5)
    m[0].metric("Claims Analyzed", f"{summary['n_claims']:,}")
    m[1].metric("Links Found", f"{summary['n_edges']:,}")
    m[2].metric("Clusters", f"{summary['n_clusters']:,}")
    m[3].metric("Largest Cluster", f"{summary['largest_cluster']:,}")
    m[4].metric("Suspicious Pairs", f"{summary['suspicious_pairs']:,}")

    if summary["n_edges"] == 0:
        st.info(
            "No claim pairs share at least the selected number of attributes. "
            "Lower **Minimum shared attributes to link** or include submitted claims with entity tags."
        )

    fig = build_network_figure(result)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    cap = (
        "Node size = number of links. Node color = fraud risk score (teal → amber → red). "
        "Red edges share 3+ attributes; grey edges share fewer."
    )
    st.caption(cap)

    clusters_df: pd.DataFrame = result["clusters_df"]
    patterns_df: pd.DataFrame = result["patterns_df"]
    suspicious_df: pd.DataFrame = result["suspicious_df"]
    nodes_df: pd.DataFrame = result["nodes_df"]
    edges_df: pd.DataFrame = result["edges_df"]

    c_left, c_right = st.columns([1.25, 1.0], gap="large")

    with c_left:
        st.markdown("#### Connected Claim Clusters")
        if clusters_df.empty:
            st.info("No multi-claim clusters found at this setting.")
        else:
            display_clusters = clusters_df.copy()
            display_clusters["avg_risk"] = display_clusters["avg_risk"].round(3)
            display_clusters["max_risk"] = display_clusters["max_risk"].round(3)
            st.dataframe(display_clusters, width="stretch", hide_index=True)

        st.markdown("#### Suspiciously Repeated Pairs (3+ shared attributes)")
        if suspicious_df.empty:
            st.caption("No pairs share 3 or more attributes.")
        else:
            susp = suspicious_df.copy()
            susp["risk_a"] = pd.to_numeric(susp["risk_a"], errors="coerce").round(3)
            susp["risk_b"] = pd.to_numeric(susp["risk_b"], errors="coerce").round(3)
            susp["shared_fields"] = susp["shared_fields"].str.replace("_", " ")
            st.dataframe(susp, width="stretch", hide_index=True)

    with c_right:
        st.markdown("#### Repeated Attribute Patterns")
        if patterns_df.empty:
            st.info("No repeated non-trivial attribute values found.")
        else:
            pat = patterns_df.copy()
            pat["attribute"] = pat["attribute"].map(lambda c: label_for(c))
            pat["shared_value"] = pat["shared_value"].astype(str).str.title()
            pat = pat.rename(
                columns={
                    "attribute": "Attribute",
                    "shared_value": "Shared Value",
                    "claim_count": "Claims",
                    "claim_ids": "Claim IDs",
                    "max_risk": "Max Risk",
                }
            )
            st.dataframe(pat, width="stretch", hide_index=True)

        with st.expander("All links (edges)"):
            if edges_df.empty:
                st.caption("No links.")
            else:
                st.dataframe(edges_df, width="stretch", hide_index=True)

    with st.expander("Claim nodes (cluster membership, degree, risk)"):
        if nodes_df.empty:
            st.caption("No nodes.")
        else:
            st.dataframe(nodes_df, width="stretch", hide_index=True)
