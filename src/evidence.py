"""Multimodal evidence checks: damage images and repair / FIR / claim documents."""
from __future__ import annotations

from io import BytesIO
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ExifTags, UnidentifiedImageError

from src.config import DB_PATH
from src.database import fetch_evidence_uploads, save_evidence_upload
from src.labels import format_inr, format_inr_band

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}

EVIDENCE_DISCLAIMER = (
    "Automated evidence checks assist a human investigator; they never replace "
    "expert or manual verification. Confirm all findings against the original "
    "documents and physical evidence before any decision."
)


# ---------------------------------------------------------------------------
# Perceptual hashes & duplicate detection
# ---------------------------------------------------------------------------
def _bits_to_hex(bits: np.ndarray) -> str:
    flat = bits.reshape(-1)
    bit_string = "".join("1" if b else "0" for b in flat)
    width = max(1, (len(bit_string) + 3) // 4)
    return f"{int(bit_string, 2):0{width}x}"


def average_hash(img: Image.Image, hash_size: int = 8) -> str:
    """Average hash (aHash) as a 16-character hex string."""
    small = img.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=float)
    return _bits_to_hex(arr > arr.mean())


def difference_hash(img: Image.Image, hash_size: int = 8) -> str:
    """Difference hash (dHash) as a 16-character hex string."""
    small = img.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    arr = np.asarray(small, dtype=float)
    return _bits_to_hex(arr[:, 1:] > arr[:, :-1])


def hamming_distance(hex_a: str | None, hex_b: str | None) -> int:
    """Count differing bits between two hex-encoded hashes."""
    if not hex_a or not hex_b:
        return 64
    try:
        return int(hex_a, 16).__xor__(int(hex_b, 16)).bit_count()
    except ValueError:
        return 64


def check_image_duplicates(
    sha256: str,
    ahash: str,
    dhash: str,
    db_path: Path = DB_PATH,
    max_hamming: int = 6,
) -> list[dict[str, Any]]:
    """Compare an image against previously uploaded images in SQLite."""
    uploads = fetch_evidence_uploads(db_path)
    if uploads.empty:
        return []
    images = uploads[uploads["file_kind"] == "image"]

    matches: list[dict[str, Any]] = []
    for _, row in images.iterrows():
        exact = bool(row.get("sha256")) and row["sha256"] == sha256
        a_dist = hamming_distance(ahash, row.get("ahash"))
        d_dist = hamming_distance(dhash, row.get("dhash"))
        if exact:
            matches.append(
                {
                    "filename": row["filename"],
                    "uploaded_at": row["uploaded_at"],
                    "claim_ref": row.get("claim_ref") or "—",
                    "match_type": "Exact duplicate (SHA-256)",
                    "distance": 0,
                }
            )
        elif min(a_dist, d_dist) <= max_hamming:
            matches.append(
                {
                    "filename": row["filename"],
                    "uploaded_at": row["uploaded_at"],
                    "claim_ref": row.get("claim_ref") or "—",
                    "match_type": "Perceptual match (aHash/dHash)",
                    "distance": int(min(a_dist, d_dist)),
                }
            )
    matches.sort(key=lambda m: m["distance"])
    return matches


# ---------------------------------------------------------------------------
# Image analysis
# ---------------------------------------------------------------------------
def _safe_exif_value(value: Any) -> Any:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").strip("\x00")
        except Exception:
            return str(value)
    if isinstance(value, (int, float, str)):
        return value
    return str(value)


def _image_metric_checks(width: int, height: int, exif: dict[str, Any], metrics: dict[str, float]) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []

    if width < 640 or height < 480:
        checks.append(
            {
                "label": "Resolution",
                "status": "warn",
                "detail": f"Low resolution {width}×{height}px (below 640×480).",
            }
        )
    else:
        checks.append(
            {
                "label": "Resolution",
                "status": "ok",
                "detail": f"{width}×{height}px ({width * height / 1_000_000:.2f} MP).",
            }
        )

    ratio = width / height if height else 0.0
    if 0.25 <= ratio <= 4.0:
        checks.append(
            {
                "label": "Aspect Ratio",
                "status": "ok",
                "detail": f"{ratio:.2f}:1 looks like a normal photo or scan.",
            }
        )
    else:
        checks.append(
            {
                "label": "Aspect Ratio",
                "status": "warn",
                "detail": f"Unusual aspect ratio {ratio:.2f}:1 — check for cropping or screenshots.",
            }
        )

    if exif["has_exif"]:
        checks.append(
            {
                "label": "EXIF Metadata",
                "status": "ok",
                "detail": f"{exif['tag_count']} EXIF tags present.",
            }
        )
    else:
        checks.append(
            {
                "label": "EXIF Metadata",
                "status": "warn",
                "detail": "No EXIF metadata found — image may be a screenshot, re-saved, or stripped.",
            }
        )

    brightness = metrics["brightness"]
    if brightness < 50:
        checks.append(
            {
                "label": "Brightness",
                "status": "warn",
                "detail": f"Very dark image (mean {brightness:.0f}/255).",
            }
        )
    elif brightness > 215:
        checks.append(
            {
                "label": "Brightness",
                "status": "warn",
                "detail": f"Over-exposed image (mean {brightness:.0f}/255).",
            }
        )
    else:
        checks.append(
            {
                "label": "Brightness",
                "status": "ok",
                "detail": f"Well lit (mean {brightness:.0f}/255).",
            }
        )

    contrast = metrics["contrast"]
    if contrast < 20:
        checks.append(
            {
                "label": "Contrast",
                "status": "warn",
                "detail": f"Low contrast (std {contrast:.1f}) — damage detail may be unclear.",
            }
        )
    else:
        checks.append(
            {
                "label": "Contrast",
                "status": "ok",
                "detail": f"Contrast std {contrast:.1f}.",
            }
        )

    sharpness = metrics["sharpness"]
    if sharpness < 30:
        checks.append(
            {
                "label": "Sharpness",
                "status": "warn",
                "detail": f"Low edge sharpness ({sharpness:.1f}) — possible blur, compression, or re-save.",
            }
        )
    else:
        checks.append(
            {
                "label": "Sharpness",
                "status": "ok",
                "detail": f"Edge sharpness score {sharpness:.1f}.",
            }
        )

    return checks


def analyze_image(
    filename: str,
    data: bytes,
    claim_ref: str | None = None,
    db_path: Path = DB_PATH,
    register: bool = True,
) -> dict[str, Any]:
    """Run integrity, metadata, quality and duplicate checks on one image."""
    result: dict[str, Any] = {
        "ok": False,
        "filename": filename,
        "file_kind": "image",
        "size_bytes": len(data),
        "sha256": None,
        "ahash": None,
        "dhash": None,
        "format": None,
        "width": None,
        "height": None,
        "exif": {},
        "metrics": {},
        "checks": [],
        "duplicates": [],
        "upload_id": None,
    }

    import hashlib

    sha256 = hashlib.sha256(data).hexdigest()
    result["sha256"] = sha256

    # 1. Integrity check (verify before full decode)
    try:
        with Image.open(BytesIO(data)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        result["checks"].append(
            {
                "label": "File Integrity",
                "status": "alert",
                "detail": f"File is corrupt, truncated, or not a valid image: {exc}",
            }
        )
        return result

    # 2. Decode and inspect
    try:
        img = Image.open(BytesIO(data))
        img.load()
    except Exception as exc:
        result["checks"].append(
            {
                "label": "File Integrity",
                "status": "alert",
                "detail": f"Image could not be decoded: {exc}",
            }
        )
        return result

    result["ok"] = True
    width, height = img.size
    result["format"] = img.format
    result["width"] = width
    result["height"] = height
    result["checks"].append(
        {
            "label": "File Integrity",
            "status": "ok",
            "detail": f"Valid {img.format} image decoded successfully.",
        }
    )

    # 3. EXIF metadata
    exif_info: dict[str, Any] = {
        "has_exif": False,
        "tag_count": 0,
        "tags": {},
        "highlights": {},
    }
    try:
        raw_exif = img.getexif()
        tags = {
            str(ExifTags.TAGS.get(tag_id, tag_id)): _safe_exif_value(value)
            for tag_id, value in raw_exif.items()
        }
        exif_info["tags"] = tags
        exif_info["tag_count"] = len(tags)
        exif_info["has_exif"] = len(tags) > 0
        highlight_keys = [
            "Make", "Model", "DateTime", "DateTimeOriginal", "Software", "Artist",
        ]
        exif_info["highlights"] = {
            k: tags[k] for k in highlight_keys if k in tags
        }
        if 34853 in raw_exif:  # GPSInfo IFD
            exif_info["highlights"]["GPSInfo"] = "Present"
    except Exception as exc:  # pragma: no cover - defensive
        exif_info["error"] = str(exc)
    result["exif"] = exif_info

    # 4. Quality heuristics
    try:
        gray_img = img.convert("L")
        if max(gray_img.size) > 1024:
            scale = 1024 / max(gray_img.size)
            gray_img = gray_img.resize(
                (max(1, int(gray_img.width * scale)), max(1, int(gray_img.height * scale))),
                Image.Resampling.LANCZOS,
            )
        arr = np.asarray(gray_img, dtype=float)
        laplacian = (
            -4 * arr[1:-1, 1:-1]
            + arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
        )
        metrics = {
            "brightness": float(arr.mean()),
            "contrast": float(arr.std()),
            "sharpness": float(laplacian.var()) if laplacian.size else 0.0,
        }
    except Exception:
        metrics = {"brightness": 0.0, "contrast": 0.0, "sharpness": 0.0}
    result["metrics"] = metrics

    result["checks"].extend(
        _image_metric_checks(width, height, exif_info, metrics)
    )

    # 5. Perceptual hashes and duplicate check
    ahash = average_hash(img)
    dhash = difference_hash(img)
    result["ahash"] = ahash
    result["dhash"] = dhash

    duplicates = check_image_duplicates(sha256, ahash, dhash, db_path=db_path)
    result["duplicates"] = duplicates
    exact = any(d["match_type"].startswith("Exact") for d in duplicates)
    if exact:
        result["checks"].append(
            {
                "label": "Duplicate Detection",
                "status": "alert",
                "detail": f"Exact duplicate of previously uploaded file '{duplicates[0]['filename']}'.",
            }
        )
    elif duplicates:
        top = duplicates[0]
        result["checks"].append(
            {
                "label": "Duplicate Detection",
                "status": "warn",
                "detail": f"Near-duplicate (distance {top['distance']}) of '{top['filename']}' — review reuse.",
            }
        )
    else:
        result["checks"].append(
            {
                "label": "Duplicate Detection",
                "status": "ok",
                "detail": "No exact or perceptual duplicate found in stored uploads.",
            }
        )

    img.close()

    # 6. Store metadata for future duplicate checks
    if register and not exact:
        try:
            result["upload_id"] = save_evidence_upload(
                filename=filename,
                file_kind="image",
                analysis={
                    "format": result["format"],
                    "width": width,
                    "height": height,
                    "metrics": metrics,
                    "exif_present": exif_info["has_exif"],
                    "checks": result["checks"],
                },
                claim_ref=claim_ref,
                sha256=sha256,
                ahash=ahash,
                dhash=dhash,
                size_bytes=len(data),
                width=width,
                height=height,
                db_path=db_path,
            )
        except Exception:
            result["upload_id"] = None

    return result


# ---------------------------------------------------------------------------
# Document extraction and rule checks
# ---------------------------------------------------------------------------
def extract_text(filename: str, data: bytes) -> dict[str, Any]:
    """Extract text from PDF / TXT / optional image OCR with graceful fallback."""
    suffix = Path(filename).suffix.lower()
    info: dict[str, Any] = {"text": "", "source": None, "warnings": []}

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
            if text:
                info["text"] = text
                info["source"] = f"pypdf ({len(reader.pages)} page(s))"
                return info
            info["warnings"].append("pypdf read the PDF but found no selectable text.")
        except ImportError:
            info["warnings"].append("pypdf is not installed.")
        except Exception as exc:
            info["warnings"].append(f"pypdf could not read the PDF: {exc}")

        try:
            import pdfplumber

            with pdfplumber.open(BytesIO(data)) as pdf:
                text = "\n".join((p.extract_text() or "") for p in pdf.pages).strip()
            if text:
                info["text"] = text
                info["source"] = f"pdfplumber ({len(text)} chars)"
                return info
        except ImportError:
            info["warnings"].append("pdfplumber is not installed (optional fallback).")
        except Exception as exc:
            info["warnings"].append(f"pdfplumber fallback failed: {exc}")

        info["warnings"].append(
            "No text layer found. This looks like a scanned PDF — OCR is needed "
            "(install pytesseract + Tesseract), or paste the key text manually."
        )
        return info

    if suffix in TEXT_EXTENSIONS:
        info["text"] = data.decode("utf-8", errors="replace").strip()
        info["source"] = "plain text"
        return info

    if suffix in IMAGE_EXTENSIONS:
        try:
            import pytesseract  # type: ignore[import-not-found]

            pytesseract.get_tesseract_version()
            img = Image.open(BytesIO(data))
            text = pytesseract.image_to_string(img).strip()
            info["text"] = text
            info["source"] = "pytesseract OCR"
            return info
        except ImportError:
            info["warnings"].append(
                "OCR is optional and not installed (pytesseract). Upload a PDF/TXT "
                "document or paste the text manually."
            )
        except Exception as exc:
            info["warnings"].append(
                f"OCR engine (Tesseract) is not available: {exc}. Upload a PDF/TXT "
                "document or paste the text manually."
            )
        return info

    info["warnings"].append(
        f"Unsupported file type '{suffix or '(none)'}'. Supported: PDF, TXT, MD, CSV, JSON."
    )
    return info


_DATE_RE = re.compile(
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}-\d{2}-\d{2}|"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
_POLICY_WORD_RE = re.compile(r"\bpolicy\b", re.IGNORECASE)
_POLICY_NO_RE = re.compile(r"\b(?:policy\s*(?:no\.?|number|#|id)?\s*[:\-]?\s*)([A-Z0-9][A-Z0-9\-]{4,})", re.IGNORECASE)
_INCIDENT_WORD_RE = re.compile(
    r"\b(incident|accident|date of loss|loss date|collision|occurred)\b", re.IGNORECASE
)
_ESTIMATE_WORD_RE = re.compile(
    r"\b(estimate|quotation|quote|invoice|repair cost|cost of repair|total amount|"
    r"labou?r|parts|paint|body shop)\b",
    re.IGNORECASE,
)
_SUPPLEMENTAL_RE = re.compile(
    r"\b(supplement(?:al|ary)?|revised estimate|additional damage|amended estimate|"
    r"re-?inspection|hidden damage)\b",
    re.IGNORECASE,
)
_VIN_RE = re.compile(r"\b([A-HJ-NPR-Z0-9]{17})\b")
_AMOUNT_RE = re.compile(
    r"(?:₹|INR\s?|Rs\.?\s?|Rupees\s?)(\d[\d,]*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_TOTAL_AMOUNT_RE = re.compile(
    r"\btotal(?:\s+(?:repair|estimate|amount|cost|due))?\s*[:\-]?\s*"
    r"(?:₹|INR\s?|Rs\.?\s?|Rupees\s?)?(\d[\d,]*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)


def _to_amount(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def _vehicle_band_bounds(band: Any) -> tuple[float, float] | None:
    if not isinstance(band, str):
        return None
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", band)]
    if not nums:
        return None
    if "less than" in band.lower():
        return 0.0, nums[0]
    if "more than" in band.lower():
        return nums[0], nums[0] * 1.5
    if len(nums) >= 2:
        return nums[0], nums[1]
    return nums[0] * 0.8, nums[0] * 1.2


def run_document_checks(
    text: str,
    claim_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rule/keyword checks for repair estimates, FIRs and claim documents."""
    context = claim_context or {}
    findings: list[dict[str, str]] = []
    lower_text = text.lower()
    stripped = text.strip()

    # 1. Incident / date reference
    dates = _DATE_RE.findall(stripped)
    has_incident_word = bool(_INCIDENT_WORD_RE.search(stripped))
    if dates or has_incident_word:
        detail_parts = []
        if dates:
            detail_parts.append(f"{len(dates)} date reference(s) found")
        if has_incident_word:
            detail_parts.append("incident language present")
        findings.append(
            {
                "rule": "incident_reference",
                "label": "Incident / Date Reference",
                "status": "ok",
                "detail": "; ".join(detail_parts) + ".",
            }
        )
    else:
        findings.append(
            {
                "rule": "incident_reference",
                "label": "Incident / Date Reference",
                "status": "warn",
                "detail": "No incident date or accident language found in the document.",
            }
        )

    # 2. Policy reference
    policy_match = _POLICY_NO_RE.search(stripped)
    has_policy = bool(policy_match) or bool(_POLICY_WORD_RE.search(stripped))
    if has_policy:
        detail = (
            f"Policy reference '{policy_match.group(1)}' found."
            if policy_match
            else "Policy language present but no policy number pattern found."
        )
        findings.append(
            {
                "rule": "policy_reference",
                "label": "Policy Reference",
                "status": "ok" if policy_match else "info",
                "detail": detail,
            }
        )
    else:
        findings.append(
            {
                "rule": "policy_reference",
                "label": "Policy Reference",
                "status": "warn",
                "detail": "No policy number or policy reference found.",
            }
        )

    # 3. Repair estimate content
    if _ESTIMATE_WORD_RE.search(stripped):
        findings.append(
            {
                "rule": "repair_estimate",
                "label": "Repair Estimate Content",
                "status": "ok",
                "detail": "Estimate / repair cost language detected.",
            }
        )
    else:
        findings.append(
            {
                "rule": "repair_estimate",
                "label": "Repair Estimate Content",
                "status": "warn",
                "detail": "No estimate, invoice, or repair cost wording found.",
            }
        )

    # 4. Supplemental repair mentions
    supplemental_hits = _SUPPLEMENTAL_RE.findall(stripped)
    if supplemental_hits:
        unique_hits = sorted({h.lower() for h in supplemental_hits})[:5]
        findings.append(
            {
                "rule": "supplemental_mentions",
                "label": "Supplemental Repair Language",
                "status": "warn",
                "detail": "Supplemental / revised repair wording detected: "
                + ", ".join(unique_hits)
                + ". Verify against the original estimate.",
            }
        )
    else:
        findings.append(
            {
                "rule": "supplemental_mentions",
                "label": "Supplemental Repair Language",
                "status": "ok",
                "detail": "No supplemental repair language detected.",
            }
        )

    # 5. Figures / amounts
    amounts = [_to_amount(m) for m in _AMOUNT_RE.findall(stripped)]
    amounts = [a for a in amounts if a is not None and a > 0]
    if amounts:
        findings.append(
            {
                "rule": "figures_present",
                "label": "Monetary Figures",
                "status": "info",
                "detail": (
                    f"{len(amounts)} amount(s) found; range "
                    f"{format_inr(min(amounts))} – {format_inr(max(amounts))}."
                ),
            }
        )
        band = _vehicle_band_bounds(context.get("VehiclePrice"))
        max_amount = max(amounts)
        if band and max_amount > band[1] * 1.25:
            findings.append(
                {
                    "rule": "figure_vs_vehicle_price",
                    "label": "Figure vs Vehicle Price",
                    "status": "warn",
                    "detail": (
                        f"Largest figure {format_inr(max_amount)} exceeds the claim's vehicle "
                        f"price band ({format_inr_band(context.get('VehiclePrice'))}, "
                        f"upper ≈ {format_inr(band[1])})."
                    ),
                }
            )

        totals = [_to_amount(m) for m in _TOTAL_AMOUNT_RE.findall(stripped)]
        totals = [t for t in totals if t is not None and t > 0]
        if len(totals) >= 2 and max(totals) > 0:
            spread = (max(totals) - min(totals)) / max(totals)
            if spread > 0.05:
                findings.append(
                    {
                        "rule": "conflicting_totals",
                        "label": "Conflicting Totals",
                        "status": "warn",
                        "detail": (
                            f"Multiple total amounts differ by {spread * 100:.1f}% "
                            f"({format_inr(min(totals))} vs {format_inr(max(totals))}) — "
                            "check for mismatched figures."
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "rule": "conflicting_totals",
                        "label": "Conflicting Totals",
                        "status": "ok",
                        "detail": f"{len(totals)} total amount(s) are consistent.",
                    }
                )

        deductible = context.get("Deductible")
        try:
            ded = float(deductible) if deductible is not None else None
        except (TypeError, ValueError):
            ded = None
        if ded and ded > 0 and max_amount < ded:
            findings.append(
                {
                    "rule": "figure_vs_deductible",
                    "label": "Figure vs Deductible",
                    "status": "info",
                    "detail": (
                        f"All figures are below the stated deductible ({format_inr(ded)}) — "
                        "confirm why a claim was filed."
                    ),
                }
            )
    else:
        findings.append(
            {
                "rule": "figures_present",
                "label": "Monetary Figures",
                "status": "warn",
                "detail": "No currency amounts found — confirm this document type expects figures.",
            }
        )

    # 6. Vehicle / VIN reference
    vin_match = _VIN_RE.search(text.upper())
    if vin_match:
        findings.append(
            {
                "rule": "vin_reference",
                "label": "VIN / Vehicle Reference",
                "status": "ok",
                "detail": f"VIN-like reference found: {vin_match.group(1)}.",
            }
        )
    elif "vin" in lower_text or "registration" in lower_text:
        findings.append(
            {
                "rule": "vin_reference",
                "label": "VIN / Vehicle Reference",
                "status": "info",
                "detail": "Vehicle reference wording present; no 17-character VIN pattern.",
            }
        )

    # 7. Text sufficiency
    if len(stripped) < 60:
        findings.append(
            {
                "rule": "text_sufficiency",
                "label": "Extracted Text Volume",
                "status": "warn",
                "detail": f"Only {len(stripped)} characters of text available — checks may be incomplete.",
            }
        )

    counts = {"ok": 0, "info": 0, "warn": 0, "alert": 0}
    for f in findings:
        counts[f["status"]] = counts.get(f["status"], 0) + 1

    return {
        "findings": findings,
        "counts": counts,
        "review_flags": counts["warn"] + counts["alert"],
        "disclaimer": EVIDENCE_DISCLAIMER,
    }


def analyze_document(
    filename: str,
    data: bytes,
    claim_context: dict[str, Any] | None = None,
    claim_ref: str | None = None,
    db_path: Path = DB_PATH,
    register: bool = True,
) -> dict[str, Any]:
    """Extract text, run rule checks, and store metadata for one document."""
    import hashlib

    extraction = extract_text(filename, data)
    text = extraction["text"]
    checks = run_document_checks(text, claim_context) if text else {
        "findings": [
            {
                "rule": "text_extraction",
                "label": "Text Extraction",
                "status": "warn",
                "detail": "; ".join(extraction["warnings"]) or "No text could be extracted.",
            }
        ],
        "counts": {"ok": 0, "info": 0, "warn": 1, "alert": 0},
        "review_flags": 1,
        "disclaimer": EVIDENCE_DISCLAIMER,
    }

    sha256 = hashlib.sha256(data).hexdigest()
    result: dict[str, Any] = {
        "ok": bool(text),
        "filename": filename,
        "file_kind": "document",
        "size_bytes": len(data),
        "sha256": sha256,
        "source": extraction["source"],
        "warnings": extraction["warnings"],
        "text": text,
        "text_preview": text[:1800],
        "char_count": len(text),
        "findings": checks["findings"],
        "counts": checks["counts"],
        "review_flags": checks["review_flags"],
        "disclaimer": EVIDENCE_DISCLAIMER,
        "upload_id": None,
    }

    if register:
        try:
            result["upload_id"] = save_evidence_upload(
                filename=filename,
                file_kind="document",
                analysis={
                    "source": extraction["source"],
                    "warnings": extraction["warnings"],
                    "counts": checks["counts"],
                    "review_flags": checks["review_flags"],
                    "findings": checks["findings"],
                },
                claim_ref=claim_ref,
                sha256=sha256,
                size_bytes=len(data),
                db_path=db_path,
            )
        except Exception:
            result["upload_id"] = None

    return result
