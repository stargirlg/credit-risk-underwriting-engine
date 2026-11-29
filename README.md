# Credit Risk Underwriting & Loan Triage Engine

An API-first credit underwriting and loan triage system designed to reduce analyst bottlenecks during high-volume lending operations.

The system separates predictive risk assessment from deterministic financial calculations and policy enforcement.

### Core Components

- **ML Risk Assessment:** A calibrated, monotonic XGBoost classifier estimates borrower default risk and uses SHAP to generate applicant-level risk explanations.
- **Deterministic Decision Engine:** Pure Python functions calculate EMI, FOIR, loan-to-income ratios, and applicable pricing while enforcing configured eligibility policies, KYC validation, and scheme rules.
- **Automated Triage:** A decision-routing layer combines risk scores and policy outcomes to categorize applications for automated processing, rejection, or manual review.
- **API-First Integration:** FastAPI exposes REST endpoints for integration with loan origination systems and operational workflows.
- **Interactive Evaluation:** A Gradio interface supports risk-score inspection, SHAP explanations, and batch application simulations.

The project evaluates automated routing through a simulated batch of 2,000 loan applications, measuring automation coverage and analyst-review requirements.
