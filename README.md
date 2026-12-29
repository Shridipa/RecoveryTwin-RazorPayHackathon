# RecoveryTwin

**Counterfactual ML for Payment Recovery**

RecoveryTwin uses predictive intelligence, counterfactual decisioning and financial optimization to determine the best recovery action for every failed payment. It estimates recovery probability, evaluates what would happen under each possible intervention, and selects the financially optimal action — while respecting cost, fatigue, and compliance constraints.

## Architecture

```
                    RECOVERYTWIN
                         │
          ┌──────────────┴──────────────┐
          │                             │
    PAYMENT SIGNALS              CUSTOMER SIGNALS
          │                             │
          └──────────────┬──────────────┘
                         │
                         ▼
              RECOVERY PREDICTOR
              (XGBoost / LightGBM)
                         │
                         ▼
               PROBABILITY CALIBRATION
              (Sigmoid / Isotonic)
                         │
                         ▼
              CAUSAL / UPLIFT MODEL
              (S-Learner / T-Learner)
                         │
                         ▼
            COUNTERFACTUAL SIMULATOR
          (4 recovery actions compared)
                         │
                         ▼
            TIME-TO-RECOVERY MODEL
           (Cox PH / Random Survival Forest)
                         │
                         ▼
              FINANCIAL OPTIMIZER
          (Expected value × Payment amount − Cost)
                         │
                         ▼
              POLICY GUARDRAILS
          (Fatigue / Retry limits / Eligibility)
                         │
                         ▼
               RECOMMENDED ACTION
          (Retry / Reminder / Alt Method / Stop)
                         │
                         ▼
                    AUDIT LOG
```

## Interventions

| ID | Intervention | Description |
|----|-------------|-------------|
| 0 | Control / No intervention | Do nothing — payment is left unmanaged |
| 1 | Retry | Automatically retry the same payment method |
| 2 | Reminder | Send a reminder to the customer |
| 3 | Alternative Payment Method | Suggest an alternative payment method |

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / Mac
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### 1. Generate and validate the dataset

Creates the synthetic payment environment and performs the initial
data-quality and leakage checks.

```bash
python scripts/generate_dataset.py
```

### 2. Analyze treatment overlap

Checks whether the four recovery strategies have sufficient statistical
overlap for causal analysis.

```bash
python scripts/analyze_treatment_overlap.py
```

### 3. Train baseline recovery models

Trains Logistic Regression and Random Forest models to establish
baseline recovery prediction performance.

```bash
python scripts/train_baseline_models.py
```

### 4. Calibrate and audit the models

Calibrates recovery probabilities, estimates treatment propensity,
and performs feature-availability and leakage audits.

```bash
python scripts/calibrate_and_audit_models.py
```

### 5. Train advanced ML models

Trains XGBoost and LightGBM recovery models and evaluates them on the
chronological test set.

```bash
python scripts/train_advanced_models.py
```

### 6. Train survival models

Estimates how quickly a failed payment is expected to recover under
different interventions.

```bash
python scripts/train_survival_models.py
```

### 7. Train causal / uplift models

Estimates heterogeneous treatment effects and determines which
interventions are more effective for different payment situations.

```bash
python scripts/train_causal_models.py
```

### 8. Run the counterfactual decision engine

Evaluates all available recovery actions for each payment and selects
the financially preferable bounded action.

```bash
python scripts/run_decision_engine.py
```

### 9. Run financial analysis

Stress-tests the recovery policy under different costs, recovery
rates, treatment degradation and economic conditions.

```bash
python scripts/run_financial_analysis.py
```

### 10. Run complete verification

Runs the complete RecoveryTwin validation suite — data quality,
leakage, positivity, calibration, models, and financial checks.

```bash
python scripts/verify_system.py
```

### 11. Run all tests

```bash
python -m pytest -q
```

## Dashboard

RecoveryTwin includes a FastAPI backend and React operations dashboard.

```bash
# Backend (API docs at http://localhost:8000/docs)
cd backend
uvicorn app.main:app --reload --port 8000

# Frontend (dashboard at http://localhost:5173)
cd frontend
npm install
npm run dev
```

## Evaluation and reproducibility

**Important:** RecoveryTwin is evaluated on a synthetic payment simulator. It does not
use Razorpay production data. Historical benchmark figures from earlier versions are
not current validated results and are intentionally not reproduced here.

Run the reproducible evaluation pipeline:

```bash
python scripts/generate_dataset.py
python scripts/run_financial_analysis.py
python scripts/run_experiment_lab.py
python -m pytest -q
```

The Phase 9 Experiment Lab compares Do Nothing, Always Retry, Max Probability,
RecoveryTwin, and a simulator-oracle upper bound. It reports paired payment-level
bootstrap intervals for expected net value, incremental value versus Do Nothing,
and regret versus the oracle. A deterministic factorial stress grid varies recovery
rates, treatment-effect strength, degradation, and intervention costs.

Reports are written to `reports/phase9/experiment_lab.md` and
`reports/phase9/experiment_lab.json`.

**Interpretation:** Bootstrap intervals are conditional on the synthetic simulator,
the generated payment sample, and the fitted policy. They do not account for
model-training uncertainty, simulator misspecification, or real-world deployment
effects. The oracle uses simulator ground-truth probabilities and is not deployable.
No result should be described as production uplift or actual merchant revenue.

## Project Structure

```
RecoveryTwin/
│
├── backend/                    FastAPI API service (deployment-hardened)
├── frontend/                   React operations dashboard
│
├── configs/
│   ├── data.yaml               Data generation parameters
│   ├── model.yaml              Model training configuration
│   ├── policy.yaml             Decision engine policy
│   └── financial.yaml          Financial scenarios & stress tests
│
├── src/recoverytwin/
│   ├── simulator/              Synthetic causal payment environment
│   ├── data/                   Validation, leakage checks
│   ├── models/                 Baseline + advanced ML models
│   ├── evaluation/             Calibration, metrics, benchmarks
│   ├── survival/               Time-to-recovery models
│   ├── causal/                 S-Learner, T-Learner, X-Learner, R-Learner
│   ├── decision/               Counterfactual decision engine
│   └── financial/              Economic model, Monte Carlo, sensitivity
│
├── scripts/                    End-to-end pipeline scripts
├── tests/                      ML, financial, backend and security tests
├── reports/                    Verification reports & figures
└── data/                       Synthetic datasets and temporal splits
```

## Data

RecoveryTwin uses a synthetic payment environment calibrated using
public ecosystem references (UPI statistics, public payment failure
datasets). No Razorpay production data is used.

## Verification

```bash
python -m pytest -q             # complete automated test suite
python scripts/verify_system.py # end-to-end verification sections
```

## License

Internal project — not for distribution.


### 12. Run the model reliability audit (Phase 10)

Run: python scripts/run_model_reliability.py

This audit compares Logistic Regression and Random Forest using the approved model feature schema. It selects the model using validation Brier score only, fits sigmoid calibration on validation predictions, and reports final metrics on the untouched chronological test period.

The report includes:
- Expanding-window temporal validation using earlier data only.
- Calibration metrics and reliability bins on the held-out test period.
- 100 training-set cluster-bootstrap refits (merchant clusters, customer fallback) with percentile intervals for Brier, PR-AUC, and ECE.
- Operational subgroup reliability (failure reason, payment method, bank, device, merchant category); small groups are suppressed.
- Train/test feature drift (numeric and categorical PSI), unseen-category rates, and robust-z out-of-distribution screening.
- A separate comparison against simulator-assigned potential-outcome probabilities when those synthetic truth columns are available.

Reports are written to reports/phase10/model_reliability.md and reports/phase10/model_reliability.json.

**Interpretation:** This is a synthetic-data reliability audit, not production evidence. The cluster bootstrap captures training-sample variability conditional on the simulator and fixed temporal test set; it does not capture simulator misspecification, future distribution shift, or deployment uncertainty. Operational subgroup summaries are not demographic fairness claims. PSI/OOD indicators are investigation signals, not automatic go/no-go gates.


## Production readiness and deployment (Phase 6)

Phase 6 adds secure deployment defaults. It does **not** claim that a live payment-provider integration or production deployment has been completed.

### Local preview

Copy `.env.example` to `.env` (real `.env.*` files are git-ignored), then use the explicitly synthetic local preview:

```bash
# .env local-only settings
ENVIRONMENT=development
DEMO_MODE=true
FRONTEND_ORIGIN=http://localhost:5173
```

Start the API with:

```bash
uvicorn backend.app.main:app --reload --port 8000 --env-file .env
```

Demo mode generates illustrative synthetic payment rows only. It does not return historical benchmark revenue, model scores, policy regret, Monte Carlo results, or scenario performance as if they were measured. Readiness reports `data_mode=demo`.

### Production configuration

Production startup fails closed unless all of the following are true:

- `ENVIRONMENT=production`
- `DEMO_MODE=false`
- `RECOVERYTWIN_API_KEY` is set to a strong, randomly generated secret (at least 32 random bytes recommended).
- `FRONTEND_ORIGIN` is the exact trusted HTTPS frontend origin.
- `CORS_ORIGINS` contains only additional exact trusted origins, comma-separated.
- The validated dataset and report artifacts are mounted at the paths configured in `backend/app/config.py`.

All data endpoints under `/api/*` require the `X-API-Key` header when the API key is configured. The liveness/readiness endpoints are public for platform probes. API responses use `Cache-Control: no-store`; request logs include request IDs, route, status and duration, but not query strings or payment payloads. Request bodies are size-bounded. CORS uses exact origin matching and does not trust arbitrary Railway subdomains.

**Do not put `RECOVERYTWIN_API_KEY` in a `VITE_*` variable or browser bundle.** A browser-visible secret is not a secret. For a public dashboard, place an authenticated backend-for-frontend or identity-aware reverse proxy in front of the API; it should authenticate the user and inject the API key server-side. Direct API clients can send the key in the request header.

### Container build

Build from the repository root:

```bash
docker build -t recoverytwin-api .
```

The image uses the smaller `backend/requirements.txt` runtime set rather than installing the full ML research toolchain. It intentionally excludes `data/`, `reports/`, and model artifacts. Mount validated runtime artifacts into the container; do not bake private payment data or secrets into the image. The container exposes port 8000 and uses `/api/health/live` as its liveness probe. Configure the platform to use `/api/health/ready` for readiness.

### Health endpoints

- `GET /api/health/live` — process liveness.
- `GET /api/health/ready` — readiness; returns HTTP 503 until the required artifacts load.
- `GET /api/health` — backwards-compatible readiness endpoint.

API documentation routes are disabled in production. Configure TLS at the deployment platform or trusted reverse proxy. Use a secret manager for API keys, restrict network access, rotate credentials, and back up mounted artifacts.

### Operational limitations

This phase provides API-key protection for service-to-service access, exact CORS allowlists, fail-closed artifact loading, readiness probes, request safeguards, security headers, request-ID logs, and a container build. It is not a substitute for user identity/session management, a WAF, distributed rate limiting, key rotation automation, encryption/key management for stored data, incident response, penetration testing, or a formal compliance review. No live payment-provider credentials or production data are included.
