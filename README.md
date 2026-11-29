# Credit Risk Underwriting & Loan Triage Engine

An API-first credit underwriting and loan triage engine built with **FastAPI**, **XGBoost**, **SHAP**, and **Gradio**. The system separates probabilistic default-risk scoring from deterministic financial and policy rules to reduce analyst workbench overload during high-volume lending surges.

## System Architecture

```mermaid
flowchart LR
    A[Loan Application] --> B[Feature Engineering: FOIR & LTI]
    B --> C[Calibrated Monotonic XGBoost]
    C --> D[Default Probability + SHAP Reason Codes]
    A --> E[Deterministic Python Rules Engine]
    E --> F[12/12 KYC Gate, RBI Cutoffs & Stamp Duty]
    D --> G{Triage Router}
    F --> G
    G -->|Pass & PD <= 12%| H[AUTO_APPROVED_STP]
    G -->|Rule Flag or 12% < PD <= 35%| I[EXCEPTION_REVIEW]
    G -->|PD > 35%| J[AUTO_DECLINE]
```

## Core Design

- **Calibrated Monotonic XGBoost:** Predicts Probability of Default (PD) with domain monotonic constraints (higher delinquency or debt-to-income never lowers risk) and post-hoc sigmoid calibration.
- **SHAP Explainability:** Uses `TreeSHAP` to generate auditable, applicant-level reason codes for every underwriting decision.
- **Deterministic Rules Engine (`rules_engine.py` & `rules_config.json`):** Enforces exact EMI/FOIR arithmetic, state-wise stamp duty, promotional scheme pricing, RBI age/CIBIL cutoffs, and a `12/12` KYC document completeness gate with zero calculation errors.
- **API + Interactive UI (`app.py`):** Exposes REST endpoints (`/underwrite`, `/triage-batch`, `/docs`) via FastAPI alongside a Gradio workbench (`/ui`) for single-applicant inspection and batch surge simulation.

## Validation & Triage Results

| Metric / Benchmark | Result | Notes |
| :--- | :--- | :--- |
| **Baseline Logistic Regression (ROC-AUC)** | `0.8658` | Linear banking scorecard benchmark |
| **Calibrated Monotonic XGBoost (ROC-AUC)** | `0.8622` | Evaluated on 20% held-out test split |
| **Calibrated Brier Score** | `0.1390` | Sigmoid probability calibration accuracy |
| **2,000-Case Surge Triage** | `61.5%` | Automated resolution (`525` STP approvals, `705` auto-declines, `770` analyst exceptions) |

## Quickstart

```bash
pip install -r requirements.txt
python train_model.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

- **Gradio Workbench UI:** `http://localhost:8000/ui`
- **Swagger API Docs:** `http://localhost:8000/docs`

## Project Structure

```text
├── app.py                  # FastAPI routes and mounted Gradio UI
├── train_model.py          # Feature engineering, model training, and calibration
├── rules_engine.py         # Deterministic financial math and queue routing
├── rules_config.json       # Configurable policy cutoffs, stamp duty, and schemes
├── requirements.txt        # Python dependencies
└── artifacts/              # Serialized XGBoost + calibrator bundle (.joblib)
```
