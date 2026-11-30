# Credit Risk Underwriting & Loan Triage Engine

An API-first credit underwriting and loan triage engine built with **FastAPI**, **XGBoost**, **SHAP**, and **Gradio**. The system decouples probabilistic default-risk scoring from deterministic financial and policy rules to reduce analyst workbench overload during high-volume lending surges.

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

## Decision Routing Logic

Every application passes through both the calibrated ML risk scorer and the deterministic rules engine (`rules_engine.py` + `rules_config.json`) before being routed into one of three operational queues:

| Decision | Destination Queue | Trigger Conditions |
| :--- | :--- | :--- |
| **`AUTO_APPROVED_STP`** | `STRAIGHT_THROUGH_DISBURSAL` | Calibrated PD $\le 12.0\%$ **and** all policy gates pass (`12/12` KYC docs, age `21–60`, CIBIL $\ge 650$, FOIR $\le 55.0\%$). |
| **`EXCEPTION_REVIEW`** | `ANALYST_WORKBENCH` | Borderline calibrated PD ($12.0\% < \text{PD} \le 35.0\%$) **or** any deterministic rule flag (missing KYC docs, CIBIL/age cutoff breach, or FOIR $> 55.0\%$). Routed with SHAP reason codes. |
| **`AUTO_DECLINE`** | `DECLINED_ARCHIVE` | Calibrated PD $> 35.0\%$ (exceeds maximum risk ceiling regardless of rule status). |

## Core Design

- **Calibrated Monotonic XGBoost:** Predicts Probability of Default (PD) with domain monotonic constraints (higher delinquency or debt-to-income never lowers predicted risk) and post-hoc sigmoid probability calibration.
- **SHAP Explainability:** Uses `TreeSHAP` to generate auditable, applicant-level feature attributions for every underwriting decision.
- **Deterministic Rules Engine (`rules_engine.py` & `rules_config.json`):** Isolates EMI/FOIR arithmetic, state-wise stamp duty, promotional scheme pricing, RBI age/CIBIL cutoffs, and the `12/12` KYC document gate in auditable Python rules separate from the ML model.
- **API + Interactive UI (`app.py`):** Exposes REST endpoints (`/underwrite`, `/triage-batch`, `/docs`) via FastAPI alongside a Gradio workbench (`/ui`) for single-applicant inspection and batch surge simulation.

## Validation & Triage Results

On the 20% held-out test split, the **Baseline Logistic Regression model (`0.8658` ROC-AUC) performed slightly better than Calibrated Monotonic XGBoost (`0.8622` ROC-AUC)**, reflecting the linear log-odds structure of the synthetic training benchmark while XGBoost preserves monotonic risk guarantees and non-linear feature interaction capacity.

| Metric / Benchmark | Result | Notes |
| :--- | :--- | :--- |
| **Baseline Logistic Regression (ROC-AUC)** | `0.8658` | Linear scorecard benchmark (slightly higher ROC-AUC on held-out test split) |
| **Calibrated Monotonic XGBoost (ROC-AUC)** | `0.8622` | Monotonic tree classifier evaluated on the same 20% test split |
| **Calibrated Brier Score** | `0.1390` | Sigmoid probability calibration accuracy (lower is better) |
| **2,000-Case Surge Triage** | `61.5%` | Automated resolution (`525` STP approvals, `705` auto-declines, `770` analyst exceptions) |

## Quickstart

1. **Install dependencies:**

```bash
pip install -r requirements.txt
```

2. **Train and serialize the calibrated model bundle:**

```bash
python train_model.py
```

3. **Start the FastAPI and Gradio server:**

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

4. **Open the interfaces:**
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
