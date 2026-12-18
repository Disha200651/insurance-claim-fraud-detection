"""SHAP drivers chart + readable table component."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.theme import PALETTE


def render_shap_drivers(drivers_df: pd.DataFrame, key: str = "shap") -> None:
    """Render a horizontal SHAP bar chart and a clean driver table."""
    if drivers_df.empty:
        st.info("No SHAP drivers available.")
        return

    plot_df = drivers_df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, max(2.6, 0.42 * len(plot_df) + 1.0)))
    colors = [PALETTE["coral"] if v > 0 else PALETTE["teal"] for v in plot_df["shap_value"]]
    ax.barh(plot_df["display_feature"], plot_df["shap_value"], color=colors, height=0.62)
    ax.axvline(0, color="#94A3B8", linewidth=1)
    ax.set_xlabel("SHAP impact on fraud risk  (→ higher risk)", fontsize=9, color="#475569")
    ax.tick_params(axis="both", labelsize=8.5, colors="#334155")
    ax.set_facecolor(PALETTE["card"])
    fig.patch.set_facecolor(PALETTE["card"])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#E2E8F0")
    ax.grid(axis="x", color="#F1F5F9", linewidth=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    table = pd.DataFrame(
        {
            "Feature": drivers_df["display_feature"],
            "Claim Value": drivers_df["claim_value"],
            "Active": drivers_df["is_active"],
            "SHAP": drivers_df["shap_value"].round(4),
            "Direction": drivers_df["direction"].map(
                {"Increases Risk": "Increases Risk", "Reduces Risk": "Reduces Risk"}
            ),
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)


def render_global_importance(imp_df: pd.DataFrame) -> None:
    """Render global mean(|SHAP|) feature importance."""
    if imp_df.empty:
        st.info("Global importance not available for this model.")
        return
    plot_df = imp_df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, max(2.4, 0.38 * len(plot_df) + 0.9)))
    ax.barh(plot_df["label"], plot_df["mean_abs_shap"], color=PALETTE["amber"], height=0.62)
    ax.set_xlabel("Mean |SHAP| across sampled claims", fontsize=9, color="#475569")
    ax.tick_params(axis="both", labelsize=8.5, colors="#334155")
    ax.set_facecolor(PALETTE["card"])
    fig.patch.set_facecolor(PALETTE["card"])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#E2E8F0")
    ax.grid(axis="x", color="#F1F5F9", linewidth=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
