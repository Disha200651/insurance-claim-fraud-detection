"""Collusion and entity overlap analysis over insurance claims."""
from __future__ import annotations

from itertools import combinations
import math
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

TAG_COLUMNS = ["claimant_tag", "garage_tag", "witness_tag", "policy_ref"]
TRIVIAL_VALUES = {"", "nan", "none", "null", "missing", "unknown", "n/a", "-", "nat"}


def _normalize_value(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip().lower()
    if text in TRIVIAL_VALUES:
        return None
    return text


def claims_from_queue(
    queue_df: pd.DataFrame,
    attributes: list[str],
    max_rows: int = 80,
) -> pd.DataFrame:
    """Standardize prioritized queue rows for network analysis."""
    if queue_df.empty:
        return pd.DataFrame()
    subset = queue_df.head(max_rows)
    out = pd.DataFrame(
        {
            "claim_id": subset["claim_id"].astype(str).values,
            "origin": "Queue",
            "risk_score": subset.get("fraud_risk_score", pd.Series(np.nan, index=subset.index)).values,
            "priority_band": subset.get("priority_band", pd.Series("", index=subset.index)).values,
        }
    )
    for attr in attributes:
        out[attr] = subset[attr].values if attr in subset.columns else np.nan
    for tag in TAG_COLUMNS:
        out[tag] = np.nan
    return out


def claims_from_submissions(
    submitted_df: pd.DataFrame,
    attributes: list[str],
    claim_refs: list[str] | None = None,
) -> pd.DataFrame:
    """Convert saved simulator submissions (payload JSON) for network analysis."""
    if submitted_df.empty:
        return pd.DataFrame()
    df = submitted_df
    if claim_refs:
        df = df[df["claim_ref"].astype(str).isin(claim_refs)]
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for _, rec in df.iterrows():
        payload = rec.get("payload") or {}
        if isinstance(payload, str):
            import json

            try:
                payload = json.loads(payload)
            except Exception:
                payload = {}
        row: dict[str, Any] = {
            "claim_id": str(rec["claim_ref"]),
            "origin": "Submitted",
            "risk_score": rec.get("risk_score", np.nan),
            "priority_band": rec.get("priority_band", ""),
        }
        for attr in attributes:
            row[attr] = payload.get(attr, np.nan)
        for tag in TAG_COLUMNS:
            row[tag] = payload.get(tag, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def combine_network_claims(
    queue_df: pd.DataFrame,
    submitted_df: pd.DataFrame,
    attributes: list[str],
    include_queue: bool = True,
    include_submitted: bool = True,
    max_queue: int = 80,
) -> pd.DataFrame:
    """Build one claim table from queue and/or submitted claims."""
    parts: list[pd.DataFrame] = []
    if include_queue and queue_df is not None and not queue_df.empty:
        parts.append(claims_from_queue(queue_df, attributes, max_rows=max_queue))
    if include_submitted and submitted_df is not None and not submitted_df.empty:
        parts.append(claims_from_submissions(submitted_df, attributes))
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["claim_id"]).reset_index(drop=True)
    return combined


def build_overlap_graph(
    claims_df: pd.DataFrame,
    attributes: list[str],
    tag_columns: list[str] | None = None,
    min_shared: int = 2,
    max_nodes: int = 150,
) -> dict[str, Any]:
    """
    Build a claim-overlap graph. Two claims are linked when they share at least
    `min_shared` non-trivial attribute/tag values. Edge weight = shared count.
    """
    tag_columns = tag_columns if tag_columns is not None else TAG_COLUMNS
    link_fields = [c for c in [*attributes, *tag_columns] if c in claims_df.columns]

    empty = {
        "graph": nx.Graph(),
        "nodes_df": pd.DataFrame(),
        "edges_df": pd.DataFrame(),
        "clusters_df": pd.DataFrame(),
        "patterns_df": pd.DataFrame(),
        "suspicious_df": pd.DataFrame(),
        "summary": {
            "n_claims": 0,
            "n_edges": 0,
            "n_clusters": 0,
            "largest_cluster": 0,
            "suspicious_pairs": 0,
            "repeated_patterns": 0,
        },
    }
    if claims_df.empty:
        return empty

    working = claims_df.copy()
    if len(working) > max_nodes:
        working = working.sort_values("risk_score", ascending=False).head(max_nodes)
    working = working.reset_index(drop=True)

    n = len(working)
    # Map (field, value) -> list of claim positions
    value_index: dict[tuple[str, str], list[int]] = {}
    for pos, rec in working.iterrows():
        for field in link_fields:
            val = _normalize_value(rec.get(field))
            if val is not None:
                value_index.setdefault((field, val), []).append(pos)

    pair_shared: dict[tuple[int, int], list[str]] = {}
    for (field, _val), positions in value_index.items():
        if len(positions) < 2:
            continue
        for a, b in combinations(positions, 2):
            pair_shared.setdefault((a, b), []).append(field)

    graph = nx.Graph()
    for pos, rec in working.iterrows():
        graph.add_node(
            pos,
            claim_id=str(rec["claim_id"]),
            origin=str(rec.get("origin", "")),
            risk_score=float(rec["risk_score"]) if pd.notna(rec.get("risk_score")) else np.nan,
            priority_band=str(rec.get("priority_band", "")),
            label_short="",
        )

    edge_rows: list[dict[str, Any]] = []
    for (a, b), fields in sorted(pair_shared.items()):
        if len(fields) < min_shared:
            continue
        fields_sorted = sorted(set(fields))
        graph.add_edge(a, b, weight=len(fields_sorted), shared_fields=fields_sorted)
        edge_rows.append(
            {
                "claim_a": working.at[a, "claim_id"],
                "claim_b": working.at[b, "claim_id"],
                "shared_count": len(fields_sorted),
                "shared_fields": ", ".join(fields_sorted),
                "risk_a": working.at[a, "risk_score"],
                "risk_b": working.at[b, "risk_score"],
            }
        )

    # Connected components -> clusters (size >= 2)
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    node_cluster: dict[int, int] = {}
    cluster_id = 0
    for comp in components:
        if len(comp) >= 2:
            cluster_id += 1
            for node in comp:
                node_cluster[node] = cluster_id
        else:
            for node in comp:
                node_cluster[node] = 0

    comp_sizes = {node: len(comp) for comp in components for node in comp}
    node_rows: list[dict[str, Any]] = []
    for pos, rec in working.iterrows():
        node = graph.nodes[pos]
        node["cluster_id"] = node_cluster.get(pos, 0)
        node["cluster_label"] = (
            f"C{node['cluster_id']}" if node["cluster_id"] > 0 else "Isolated"
        )
        node["label_short"] = str(rec["claim_id"]).replace("CLM-", "#").replace("SUB-", "S:")
        max_edge_weight = max(
            (graph.edges[e]["weight"] for e in graph.edges(pos)), default=0
        )
        is_suspicious = bool(
            node_cluster.get(pos, 0) > 0
            and (comp_sizes.get(pos, 1) >= 3 or max_edge_weight >= 3)
        )
        node_rows.append(
            {
                "claim_id": rec["claim_id"],
                "origin": rec.get("origin", ""),
                "risk_score": rec.get("risk_score", np.nan),
                "priority_band": rec.get("priority_band", ""),
                "cluster_id": node["cluster_id"],
                "cluster_label": node["cluster_label"],
                "degree": int(graph.degree(pos)),
                "max_shared": int(max_edge_weight),
                "suspicious": is_suspicious,
            }
        )
    nodes_df = pd.DataFrame(node_rows).sort_values(
        ["cluster_id", "degree", "risk_score"], ascending=[False, False, False]
    ).reset_index(drop=True) if node_rows else pd.DataFrame()
    edges_df = (
        pd.DataFrame(edge_rows).sort_values(["shared_count", "risk_a"], ascending=False).reset_index(drop=True)
        if edge_rows
        else pd.DataFrame(columns=["claim_a", "claim_b", "shared_count", "shared_fields", "risk_a", "risk_b"])
    )

    # Cluster summary
    cluster_rows: list[dict[str, Any]] = []
    for cid in sorted({c for c in node_cluster.values() if c > 0}):
        members = [p for p, c in node_cluster.items() if c == cid]
        member_ids = working.loc[members, "claim_id"].astype(str).tolist()
        risks = working.loc[members, "risk_score"].astype(float)
        sub_edges = edges_df[
            edges_df["claim_a"].isin(member_ids) & edges_df["claim_b"].isin(member_ids)
        ] if not edges_df.empty else edges_df
        shared_counter: dict[str, int] = {}
        for fields_str in sub_edges.get("shared_fields", []):
            for field in str(fields_str).split(", "):
                if field:
                    shared_counter[field] = shared_counter.get(field, 0) + 1
        top_fields = ", ".join(
            k for k, _ in sorted(shared_counter.items(), key=lambda kv: -kv[1])[:4]
        )
        origins = working.loc[members, "origin"].value_counts().to_dict()
        cluster_rows.append(
            {
                "cluster": f"C{cid}",
                "claims": len(members),
                "claim_ids": ", ".join(member_ids[:12])
                + (" …" if len(member_ids) > 12 else ""),
                "avg_risk": round(float(risks.mean()), 3) if len(risks) else np.nan,
                "max_risk": round(float(risks.max()), 3) if len(risks) else np.nan,
                "internal_links": int(len(sub_edges)),
                "top_shared_fields": top_fields or "—",
                "origins": ", ".join(f"{k}: {v}" for k, v in origins.items()),
            }
        )
    clusters_df = (
        pd.DataFrame(cluster_rows).sort_values(["claims", "max_risk"], ascending=False).reset_index(drop=True)
        if cluster_rows
        else pd.DataFrame(columns=["cluster", "claims", "claim_ids", "avg_risk", "max_risk", "internal_links", "top_shared_fields", "origins"])
    )

    # Repeated attribute patterns
    pattern_rows: list[dict[str, Any]] = []
    for (field, val), positions in value_index.items():
        if len(positions) < 2:
            continue
        ids = working.loc[positions, "claim_id"].astype(str).tolist()
        pattern_rows.append(
            {
                "attribute": field,
                "shared_value": val,
                "claim_count": len(positions),
                "claim_ids": ", ".join(ids[:12]) + (" …" if len(ids) > 12 else ""),
                "max_risk": round(
                    float(working.loc[positions, "risk_score"].astype(float).max()), 3
                ),
            }
        )
    patterns_df = (
        pd.DataFrame(pattern_rows)
        .sort_values(["claim_count", "max_risk"], ascending=False)
        .head(25)
        .reset_index(drop=True)
        if pattern_rows
        else pd.DataFrame(columns=["attribute", "shared_value", "claim_count", "claim_ids", "max_risk"])
    )

    suspicious_df = (
        edges_df[edges_df["shared_count"] >= max(3, min_shared)].reset_index(drop=True)
        if not edges_df.empty
        else edges_df
    )

    summary = {
        "n_claims": int(n),
        "n_edges": int(len(edges_df)),
        "n_clusters": int(len(clusters_df)),
        "largest_cluster": int(clusters_df["claims"].max()) if not clusters_df.empty else 0,
        "suspicious_pairs": int(len(suspicious_df)),
        "repeated_patterns": int(len(patterns_df)),
    }

    return {
        "graph": graph,
        "nodes_df": nodes_df,
        "edges_df": edges_df,
        "clusters_df": clusters_df,
        "patterns_df": patterns_df,
        "suspicious_df": suspicious_df,
        "summary": summary,
    }


def build_network_figure(result: dict[str, Any], height: int = 560):
    """Create a Plotly network figure for the overlap graph."""
    import plotly.graph_objects as go

    graph: nx.Graph = result["graph"]
    nodes_df: pd.DataFrame = result["nodes_df"]
    edges_df: pd.DataFrame = result["edges_df"]

    if graph.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(
            height=height,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=10, b=10),
            annotations=[
                dict(
                    text="No claims to display yet.",
                    showarrow=False,
                    font=dict(color="#64748B", size=14),
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                )
            ],
        )
        return fig

    n = graph.number_of_nodes()
    if n == 1:
        pos = {0: np.array([0.0, 0.0])}
    else:
        k = 1.6 / math.sqrt(n)
        pos = nx.spring_layout(graph, seed=42, k=k, iterations=90)

    node_pos = {node: np.asarray(xy, dtype=float) for node, xy in pos.items()}

    edge_traces = []
    for _, edge in edges_df.iterrows():
        a = nodes_df.index[nodes_df["claim_id"] == edge["claim_a"]]
        b = nodes_df.index[nodes_df["claim_id"] == edge["claim_b"]]
        if len(a) == 0 or len(b) == 0:
            continue
        if a[0] not in node_pos or b[0] not in node_pos:
            continue
        xa, ya = node_pos[a[0]]
        xb, yb = node_pos[b[0]]
        weight = int(edge["shared_count"])
        edge_traces.append(
            go.Scatter(
                x=[xa, xb, None],
                y=[ya, yb, None],
                mode="lines",
                line=dict(
                    width=min(1.0 + weight * 0.9, 6.0),
                    color="#DC2626" if weight >= 3 else "#94A3B8",
                ),
                opacity=0.55 if weight < 3 else 0.8,
                hoverinfo="text",
                text=f"{edge['claim_a']} ↔ {edge['claim_b']}<br>Shared {weight}: {edge['shared_fields']}",
                showlegend=False,
            )
        )

    xs = [node_pos[i][0] for i in nodes_df.index if i in node_pos]
    ys = [node_pos[i][1] for i in nodes_df.index if i in node_pos]
    risks = nodes_df["risk_score"].astype(float).fillna(0.0).tolist()
    sizes = (12 + 5 * nodes_df["degree"].astype(float).clip(upper=8)).tolist()
    labels = nodes_df["claim_id"].astype(str).tolist()
    hover = [
        (
            f"<b>{row['claim_id']}</b><br>Origin: {row['origin']}<br>"
            f"Risk: {row['risk_score']:.3f}<br>Band: {row['priority_band']}<br>"
            f"Cluster: {row['cluster_label']} · Links: {row['degree']}"
        )
        for _, row in nodes_df.iterrows()
    ]
    text_labels = nodes_df["claim_id"].astype(str).str.replace("CLM-", "#", regex=False).str.replace("SUB-", "S:", regex=False).tolist()

    node_trace = go.Scatter(
        x=xs,
        y=ys,
        mode="markers+text",
        text=text_labels,
        textposition="bottom center",
        textfont=dict(size=9, color="#334155"),
        hovertext=hover,
        hoverinfo="text",
        marker=dict(
            size=sizes,
            color=risks,
            colorscale=[
                [0.0, "#0D9488"],
                [0.45, "#D97706"],
                [0.75, "#DC2626"],
                [1.0, "#991B1B"],
            ],
            cmin=0.0,
            cmax=max(0.6, max(risks) if risks else 1.0),
            line=dict(width=1.5, color="#FFFFFF"),
            colorbar=dict(title=dict(text="Risk", font=dict(size=11)), thickness=10, len=0.6),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[*edge_traces, node_trace])
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=16, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        hoverlabel=dict(bgcolor="#1E293B", font=dict(color="#F8FAFC", size=12)),
    )
    return fig
