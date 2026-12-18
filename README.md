# ClaimGuard SIU — Insurance Claim Fraud Review

A human-in-the-loop AI/ML triage web application built with **Python**, **scikit-learn**, **XGBoost**, **SHAP**, **SQLite**, and **Streamlit** to help Special Investigation Unit (SIU) teams prioritize potentially fraudulent vehicle insurance claims for human review.

> **Decision Support Only:** This system never rejects or approves a claim automatically. Risk scores exist solely to rank claims for human investigators to verify against evidence. All decisions are logged by a person.

All money values in the app are shown in **Indian rupees (INR, ₹)** with Indian digit grouping (for example ₹12,34,567). The stored numeric values from the dataset are not converted; only currency labels and display formatting use INR.

---

## Key Features

- **Leak-Free ML Pipeline:** Stratified `70% / 15% / 15%` train/validation/test split performed *before* fitting imputers, encoders, scalers, or SMOTE resamplers.
- **Hidden Placeholder Cleaning:** Detects and handles non-standard placeholders (e.g., `Age == 0` in 320 records) and drops unique identifiers (`PolicyNumber`) to prevent memorization.
- **Imbalance Handling Comparison:** Evaluates `class_weight` / `scale_pos_weight` against `SMOTE` (wrapped inside `imblearn.pipeline.Pipeline` strictly on training folds).
- **Multi-Model Architecture:**
  - **Logistic Regression** (baseline), with class weights and SMOTE variants
  - **Random Forest**, with class weights and SMOTE variants
  - **XGBoost** (primary supervised scorer; `xgb_pos_weight` and `xgb_smote`)
  - **Isolation Forest** (unsupervised anomaly index to flag unusual claims alongside supervised risk)
- **Capacity-Based Threshold Tuning:** Decision thresholds are calibrated on the **validation set** based on how many claims investigators can realistically review (default: top 15%), then verified once on the untouched test set.
- **Explainability (SHAP):** Per-claim SHAP risk drivers and global feature importance charts mapped back to human-readable claim attributes.
- **Fairness & Calibration Audit:** PR curves + PR-AUC across all models, probability calibration curves + Brier score, confusion matrices, and subgroup fairness (FPR, FNR, Precision, Recall, Flag Rate, max FPR disparity gap) across `AgeOfPolicyHolder`, `Sex`, and `MaritalStatus`.
- **Feature Hygiene:** `RepNumber` (and `PolicyNumber`) are excluded from default fraud modeling to prevent ID leakage. `RepNumber` is inspected separately in the clearly labeled **Operational / Rep ID Audit** view.
- **Clean SHAP Explanations:** Feature names (including `nom__` / `ord__` / `num__` prefixes and one-hot suffixes) map to human-readable labels. One-hot drivers show the claim's actual value and an explicit Active (Yes / No) flag, never a category from another column.
- **Triage Queue (Visual Claim Cards):** Claims are shown as cards, not a flat table. Each card has:
  - a color band and left border by risk level (red = high priority, amber = moderate, teal = routine),
  - a risk meter with the decision cut-off line,
  - the top 3 plain-language reasons that push the score up (from SHAP), such as "Address Change at Claim: 2 to 3 years" or "Deductible (INR): 500",
  - fact chips (area, fault, police report, witness, age, claim history),
  - an **Inspect** button that opens the claim in the Claim Inspector.
  The page also has a color legend, search, risk threshold slider, band selector, cards-to-show selector, CSV download, and a collapsible plain-table view.
- **Live Claim Intake & What-If Simulator:** Enter/edit a claim or load presets (High-Risk Pattern, Routine Claim, Edge Case). Real-time inference uses the selected supervised model + Isolation Forest anomaly index + SHAP drivers. Adjust any input and the risk score, priority band, and top reasons update immediately. Submitted claims are saved to SQLite.
- **Multimodal Evidence Verification:** Upload damage photos (integrity, resolution, aspect ratio, EXIF, brightness/contrast/sharpness heuristics, SHA-256 and perceptual aHash/dHash duplicate checks) and repair estimates / FIR / claim PDFs or text (pypdf extraction with pdfplumber fallback, optional OCR, keyword and figure rules). Amount checks read Indian currency formats (`₹`, `INR`, `Rs`, `Rs.`, `Rupees`) and show results in INR. Automated checks assist, never replace, human verification.
- **Collusion & Entity Overlap Explorer:** `networkx` + Plotly graph linking claims that share matching attributes or entity tags (claimant, garage, witness, policy reference). Surfaces connected clusters, repeated patterns, and suspicious pairs.
- **SQLite Persistence (`fraud_audit.db`):** Investigator decisions (`Confirm Fraud`, `Clear Claim`, `Need More Information`), submitted claims, and evidence upload metadata persist across refreshes and restarts, with filtering and CSV export.
- **Professional Web-App UI:** Light palette (`#F8FAFC` canvas, `#FFFFFF` cards, `#E2E8F0` borders, `#1E293B` text, amber `#D97706` / teal `#0D9488` / coral `#DC2626` accents). A branded left sidebar holds page navigation and scoring settings, plus a top header bar. Includes structured Claim Dossier cards and `width="stretch"` widgets. No decorative emoji.

---

## App Pages

| Page | What it does |
|---|---|
| **Overview** | Explains the workflow in plain language and links to every page. |
| **Triage Queue** | All claims ranked by fraud risk score as color-coded cards with reasons and risk meter. |
| **Claim Inspector** | One claim in detail: risk score, SHAP reasons, dossier, and the human decision form. |
| **New Claim Simulator** | Enter or edit a claim and see the risk score update live. Saves submitted claims. |
| **Evidence Check** | Analyze damage photos and claim / repair / FIR documents. |
| **Collusion Network** | Find claims that share people, garages, witnesses, or policy references. |
| **Model Performance** | Compare models, check calibration and fairness, and view the Rep ID audit. |
| **Submitted Claims** | Review claims saved from the simulator and log decisions. |
| **Decisions Log** | Audit trail of all investigator decisions saved in SQLite. |

---

## Dataset & Honest Substitutes

- **Source:** Kaggle — *Vehicle Claim Fraud Detection* (`shivamb`, `fraud_oracle.csv`)
- **Size:** `15,420` rows, `33` columns (`14,497` legitimate vs. `923` fraudulent, **~6.0% fraud rate**)
- **Known Limitations & Substitutes:**
  - **Claim Amount:** Not present in `fraud_oracle.csv`. Substituted with `VehiclePrice` (banded price ranges) and `Deductible` as proxies for financial exposure.
  - **Exact Policy Duration:** Not present as numeric months/years. Substituted with `Days_Policy_Accident` and `Days_Policy_Claim`.
  - **Incident Type:** Substituted with `BasePolicy`, `PolicyType`, `AccidentArea`, and `Fault`.
  - **Data Placeholders:** `320` rows have `Age == 0`, which are converted to `NaN` and imputed using the training-set median.
  - **Currency:** The dataset has bare numeric money fields with no currency. The app labels and formats them as INR.

---

## Results Snapshot (Unseen Test Set, 15% Review Capacity)

Thresholds are chosen on the validation set. Values below come from `models/evaluation_report.json`.

| Model | PR-AUC | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `xgb_smote` | 0.270 | 0.213 | 0.486 | 0.296 | 0.114 |
| `xgb_pos_weight` (primary) | 0.262 | 0.227 | 0.507 | 0.314 | 0.109 |
| `rf_class_weight` | 0.226 | 0.190 | 0.464 | 0.269 | 0.126 |
| `rf_smote` | 0.199 | 0.187 | 0.464 | 0.266 | 0.128 |
| `logreg_smote` | 0.159 | 0.158 | 0.384 | 0.224 | 0.130 |
| `logreg_class_weight` | 0.151 | 0.153 | 0.362 | 0.215 | 0.127 |
| `isolation_forest` (anomaly index) | 0.075 | 0.071 | 0.174 | 0.100 | 0.145 |

Fraud is rare (~6%), so precision stays low even for the best model. The app presents scores as review priorities for a human investigator, not as proof of fraud.

---

## Run Locally

Run all commands from the project root.

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Put fraud_oracle.csv in data/raw/, then run the pipeline
python -m src.data_loader     # audit and clean the raw data
python -m src.features        # create domain flags and stratified splits
python -m src.train           # train all models and Isolation Forest
python -m src.evaluate        # test metrics, fairness audit, report JSON

# 3. Start the web app
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` in a browser. `.streamlit/config.toml` sets the light theme and minimal toolbar.

---

## Project Structure

```text
insurance-fraud-detection/
├── data/
│   ├── raw/                      # Place fraud_oracle.csv here
│   └── processed/                # Generated stratified train/val/test splits (.parquet)
├── notebooks/
│   └── 01_eda_and_checks.ipynb
├── src/
│   ├── config.py                 # Paths, column lists, ordinal mappings, model drop columns
│   ├── data_loader.py            # Load CSV, audit & clean placeholders, Operational / Rep ID Audit
│   ├── features.py               # Domain flags, stratified split, ColumnTransformer, SMOTE
│   ├── train.py                  # Train LogReg, RF, XGBoost (weights vs SMOTE) & Isolation Forest
│   ├── evaluate.py               # PR/PR-AUC, calibration + Brier, capacity threshold, fairness audit
│   ├── explain.py                # One-hot-aware SHAP local, global, and batch risk-factor explanations
│   ├── labels.py                 # Human-readable feature labels, one-hot parsing, INR formatting
│   ├── intake.py                 # Live claim intake presets, scoring, priority bands, what-if helpers
│   ├── evidence.py               # Image quality/EXIF/hash duplicate checks, PDF/text and INR figure rules
│   ├── network.py                # Collusion & entity overlap graph (networkx + Plotly)
│   └── database.py               # SQLite CRUD: decisions, submitted claims, evidence uploads
├── models/                       # Saved .joblib models, evaluation_report.json, training_metadata.json
├── app/
│   ├── theme.py                  # Light theme CSS and UI primitives (header, badges, banners, cards)
│   ├── streamlit_app.py          # ClaimGuard SIU web dashboard entry point
│   └── components/
│       ├── overview.py           # Overview page and workflow guide
│       ├── queue.py              # Triage Queue with color-coded claim cards
│       ├── inspector.py          # Claim Inspector and decision form
│       ├── dossier.py            # Claim Dossier card
│       ├── shap.py               # SHAP driver display
│       ├── intake.py             # New Claim Simulator
│       ├── evidence.py           # Evidence Check
│       ├── network.py            # Collusion Network
│       ├── evaluation.py         # Model Performance and fairness audit
│       └── submissions.py        # Submitted Claims and Decisions Log
├── .streamlit/
│   └── config.toml               # Light theme and minimal toolbar settings
├── fraud_audit.db                # SQLite audit database (created at runtime)
├── requirements.txt              # Includes networkx, Pillow, pypdf (pytesseract optional)
└── README.md
```
