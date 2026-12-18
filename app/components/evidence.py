"""Evidence & Document Check panel: damage photos and repair / FIR / claim docs."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.theme import badge
from src.database import fetch_evidence_uploads, fetch_submitted_claims
from src.evidence import EVIDENCE_DISCLAIMER, analyze_document, analyze_image

STATUS_ICON = {"ok": "✅", "info": "ℹ️", "warn": "⚠️", "alert": "🚨"}
STATUS_KIND = {"ok": "ok", "info": "info", "warn": "warn", "alert": "alert"}


def _finding_row(label: str, status: str, detail: str) -> str:
    return (
        f'<div class="cs-finding">'
        f'<span>{STATUS_ICON.get(status, "•")}</span>'
        f'<div class="detail"><span class="name">{label}</span> — {detail}</div>'
        f'{badge(status.upper(), STATUS_KIND.get(status, "neutral"))}'
        f"</div>"
    )


def _claim_context_options() -> dict[str, dict[str, Any]]:
    """Build selectable claim contexts from submitted claims."""
    options: dict[str, dict[str, Any]] = {"(none — document only)": {}}
    try:
        subs = fetch_submitted_claims()
    except Exception:
        subs = None
    if subs is not None and not subs.empty:
        for _, rec in subs.head(50).iterrows():
            payload = rec.get("payload") or {}
            ctx = {
                "VehiclePrice": payload.get("VehiclePrice"),
                "Deductible": payload.get("Deductible"),
            }
            label = f"{rec['claim_ref']} · risk {float(rec['risk_score']):.3f}"
            options[label] = ctx
    return options


def _render_image_result(res: dict[str, Any], file_bytes: bytes, key: str) -> None:
    st.markdown(f"##### {res['filename']}")
    if not res["ok"]:
        for chk in res["checks"]:
            st.markdown(_finding_row(chk["label"], chk["status"], chk["detail"]), unsafe_allow_html=True)
        return

    img_col, info_col = st.columns([1.0, 1.5], gap="medium")
    with img_col:
        try:
            st.image(file_bytes, width="stretch")
        except Exception:
            st.warning("Preview could not be rendered.")
    with info_col:
        m = st.columns(4)
        m[0].metric("Resolution", f"{res['width']}×{res['height']}")
        m[1].metric("Format", str(res["format"] or "—"))
        m[2].metric("Size", f"{res['size_bytes'] / 1024:.0f} KB")
        m[3].metric("EXIF tags", f"{res['exif'].get('tag_count', 0)}")

        metrics = res.get("metrics", {})
        q = st.columns(3)
        q[0].metric("Brightness", f"{metrics.get('brightness', 0):.0f}/255")
        q[1].metric("Contrast", f"{metrics.get('contrast', 0):.1f}")
        q[2].metric("Sharpness", f"{metrics.get('sharpness', 0):.1f}")

    for chk in res["checks"]:
        st.markdown(_finding_row(chk["label"], chk["status"], chk["detail"]), unsafe_allow_html=True)

    if res.get("duplicates"):
        with st.expander(f"Duplicate matches ({len(res['duplicates'])})", expanded=True):
            for dup in res["duplicates"]:
                st.markdown(
                    f"- **{dup['match_type']}** → `{dup['filename']}` "
                    f"(claim {dup['claim_ref']}, uploaded {dup['uploaded_at']}, distance {dup['distance']})"
                )

    highlights = res.get("exif", {}).get("highlights", {})
    if highlights:
        with st.expander("EXIF highlights"):
            st.dataframe(
                [{"Tag": k, "Value": str(v)} for k, v in highlights.items()],
                width="stretch",
                hide_index=True,
            )
    with st.expander("File hashes (for duplicate auditing)"):
        st.code(
            f"SHA-256 : {res['sha256']}\naHash   : {res['ahash']}\ndHash   : {res['dhash']}",
            language="text",
        )
    st.divider()


def render_evidence_tab() -> None:
    """Render the multimodal evidence verification panel."""
    st.markdown(
        f'<div class="advisory-banner"><span></span><span>{EVIDENCE_DISCLAIMER}</span></div>',
        unsafe_allow_html=True,
    )

    ctx_options = _claim_context_options()
    selected_ctx_label = st.selectbox(
        "Attach evidence to a submitted claim (optional context for figure checks)",
        options=list(ctx_options.keys()),
        index=0,
    )
    claim_context = ctx_options.get(selected_ctx_label, {})
    claim_ref = None if selected_ctx_label.startswith("(none") else selected_ctx_label.split(" · ")[0]

    photo_tab, doc_tab = st.tabs(["Damage Photos", "Repair Estimates / FIR / Claim Documents"])

    with photo_tab:
        st.caption(
            "Checks file integrity, resolution, aspect ratio, EXIF metadata, brightness / contrast / "
            "sharpness heuristics, and exact (SHA-256) + perceptual (aHash / dHash) duplicates."
        )
        files = st.file_uploader(
            "Upload damage photos (PNG, JPG, WEBP)",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            accept_multiple_files=True,
            key="evidence_photo_uploader",
        )
        if st.button("Analyze photos", type="primary", key="analyze_photos_btn"):
            if not files:
                st.warning("Upload at least one photo first.")
            else:
                results = []
                for uploaded in files:
                    data = uploaded.getvalue()
                    res = analyze_image(
                        filename=uploaded.name,
                        data=data,
                        claim_ref=claim_ref,
                        register=True,
                    )
                    results.append({"result": res, "bytes": data})
                st.session_state["evidence_photo_results"] = results

        stored_results = st.session_state.get("evidence_photo_results", [])
        if stored_results:
            for idx, item in enumerate(stored_results):
                _render_image_result(item["result"], item["bytes"], key=f"photo_{idx}")
        else:
            st.info("No photos analyzed yet in this session. Upload damage photos and click **Analyze photos**.")

        uploads = fetch_evidence_uploads()
        if not uploads.empty:
            img_uploads = uploads[uploads["file_kind"] == "image"]
            with st.expander(f"Previously uploaded images ({len(img_uploads)}) — duplicate reference store"):
                if img_uploads.empty:
                    st.caption("No images stored yet.")
                else:
                    show_cols = [
                        c for c in ["id", "uploaded_at", "claim_ref", "filename", "width", "height",
                                    "sha256", "ahash", "dhash", "size_bytes"]
                        if c in img_uploads.columns
                    ]
                    st.dataframe(img_uploads[show_cols], width="stretch", hide_index=True)

    with doc_tab:
        st.caption(
            "Extracts text from PDF (pypdf → pdfplumber fallback) or TXT files, then runs keyword and "
            "figure rules: incident / policy references, repair estimate content, supplemental repair "
            "mentions, conflicting totals, and vehicle price band mismatches."
        )
        doc_files = st.file_uploader(
            "Upload repair estimates, FIR, or claim documents (PDF, TXT, MD, CSV, JSON)",
            type=["pdf", "txt", "md", "csv", "json"],
            accept_multiple_files=True,
            key="evidence_doc_uploader",
        )
        pasted_text = st.text_area(
            "…or paste document text directly",
            height=140,
            placeholder="Paste FIR / repair estimate / claim form text here…",
            key="evidence_pasted_text",
        )
        if st.button("Analyze documents", type="primary", key="analyze_docs_btn"):
            results = []
            for uploaded in doc_files:
                results.append(
                    analyze_document(
                        filename=uploaded.name,
                        data=uploaded.getvalue(),
                        claim_context=claim_context,
                        claim_ref=claim_ref,
                        register=True,
                    )
                )
            if pasted_text.strip():
                results.append(
                    analyze_document(
                        filename="pasted_document.txt",
                        data=pasted_text.encode("utf-8"),
                        claim_context=claim_context,
                        claim_ref=claim_ref,
                        register=True,
                    )
                )
            if not results:
                st.warning("Upload a document or paste text first.")
            st.session_state["evidence_doc_results"] = results

        stored_docs = st.session_state.get("evidence_doc_results", [])
        if stored_docs:
            for res in stored_docs:
                st.markdown(f"##### {res['filename']}")
                counts = res["counts"]
                d = st.columns(4)
                d[0].metric("Characters", f"{res['char_count']:,}")
                d[1].metric("Checks OK", counts.get("ok", 0))
                d[2].metric("Warnings", counts.get("warn", 0) + counts.get("alert", 0))
                d[3].metric("Source", res.get("source") or "—")

                if res.get("warnings"):
                    for warning in res["warnings"]:
                        st.markdown(
                            _finding_row("Extraction Note", "info", warning),
                            unsafe_allow_html=True,
                        )
                for finding in res["findings"]:
                    st.markdown(
                        _finding_row(finding["label"], finding["status"], finding["detail"]),
                        unsafe_allow_html=True,
                    )
                if res.get("text_preview"):
                    with st.expander("Extracted text preview"):
                        st.text(res["text_preview"])
                st.divider()
        else:
            st.info("No documents analyzed yet in this session. Upload a PDF/TXT or paste text and click **Analyze documents**.")

        uploads = fetch_evidence_uploads()
        if not uploads.empty:
            doc_uploads = uploads[uploads["file_kind"] == "document"]
            with st.expander(f"Previously analyzed documents ({len(doc_uploads)})"):
                if doc_uploads.empty:
                    st.caption("No documents stored yet.")
                else:
                    show_cols = [
                        c for c in ["id", "uploaded_at", "claim_ref", "filename", "file_type", "size_bytes"]
                        if c in doc_uploads.columns
                    ]
                    st.dataframe(doc_uploads[show_cols], width="stretch", hide_index=True)

    st.caption("" + EVIDENCE_DISCLAIMER)
