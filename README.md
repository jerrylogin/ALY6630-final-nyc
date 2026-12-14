# Manhattan Sale Prices Around Congestion Pricing

ALY6630 final project, Northeastern University. Team: Gifty Afful, Uday Patel, Jerry Sun, Yuqi Wang, Yingtong Yuan.

New York's congestion pricing began on January 5, 2025 for Manhattan south of 60th Street. We ask whether apartment sale prices inside the zone changed relative to the Upper West and Upper East Sides in the first year of tolling, and how far the public data can answer that.

**Main finding.** Zone prices fell by about 4.6% relative to the comparison area (95% CI −9.0% to +0.1%). However, the same comparison shows declines of similar size before the toll existed. That makes this an association, not an effect of the toll. The full argument is in [`reports/drafts/ALY6630_Final_Report.md`](reports/drafts/ALY6630_Final_Report.md).

- **Dashboard:** [Live Streamlit dashboard](https://aly6630-final-nyc-bkuuan4ci8apfmp2eneybu.streamlit.app/)
- **Status:** ![CI](https://github.com/jerrylogin/ALY6630-final-nyc/actions/workflows/ci.yml/badge.svg)

## Data layers

```
NYC Open Data / NY State Open Data (Socrata APIs)
        │  src/ingest.py
        ▼
bronze   data/bronze/   raw pulls, unchanged apart from column types        (not in git)
        │  src/clean.py, src/zone.py
        ▼
silver   data/silver/   one row per cleaned residential sale, with study group  (not in git)
        │  src/model.py, src/event_study.py, checks …  →  reports/*.json, figures
        ▼
gold     data/gold/     small aggregate tables for the dashboard               (in git)
        │
        ├─▶ dashboard/app.py   (Streamlit)
        └─▶ reports/drafts/    (Markdown, Word, PDF)
```

| Layer | Contents | Built by |
|---|---|---|
| Bronze | Annualized sales (w2pb-icbu), MapPLUTO (64uk-42ks), condo units and billing lots (eguu-7ie3, p8u6-a6it), congestion zone polygon (srxy-5nxn), 311 requests (erm2-nwe9) | `src/ingest.py` |
| Silver | `sales_clean.parquet`: market sales of apartments, package deals collapsed, impossible values set to missing, MapPLUTO attributes joined. `sales_zoned.parquet`: the same with zone / comparison / backup group | `src/clean.py`, `src/zone.py` |
| Gold | Quarterly price medians with IQR and n, mapped sales, the zone polygon, every DiD estimate with its role, placebos, event study, assumption verdicts, model metrics, feature importance, cleaning steps, missingness, 311 context | `src/gold.py` |

Bronze and silver stay out of git: they are large (about 130 MB) and can be rebuilt from the APIs. Gold is small (about 0.6 MB) and versioned, so CI and the deployed dashboard run without the raw data. Every gold table is checked in `tests/test_gold.py` for columns, unique keys, value ranges and agreement with the result files.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The whole pipeline (pulls data, needs internet; about 3 minutes after the pull):

```bash
python -m src.pipeline
```

Start from a later stage, or list the steps without running them:

```bash
python -m src.pipeline --from silver
python -m src.pipeline --from gold --to gold
python -m src.pipeline --dry-run
```

Dashboard:

```bash
streamlit run dashboard/app.py
```

Tests:

```bash
pytest
```

## Repository layout

| Path | What it holds |
|---|---|
| `src/` | Pipeline modules, one per step; `src/pipeline.py` runs them in order |
| `tests/` | Unit tests on simulated data, gold-layer checks, dashboard smoke test |
| `dashboard/` | Streamlit app and its minimal requirements |
| `reports/` | Result files (`*.json`), figures, report drafts, presentation notes |
| `notebooks/` | Exploratory data analysis |
| `PLAN.md` | Analysis plan, decisions and change log |
| `.github/` | CI workflow and pull request template |

## How we work

- `main` holds reviewed work only. Each change is made on its own branch and merged through a pull request that a teammate reviews.
- CI (`.github/workflows/ci.yml`) runs on every push and pull request:
  - unit tests
  - gold-layer checks
  - a dashboard smoke test that opens every page
  - a pipeline dry run
- When results change, rerun the affected stages with `python -m src.pipeline --from <stage>` and commit the outputs from that one run. The pull request template asks for the numbers that moved.
- Decisions and their reasons are logged in `PLAN.md`.

## Deployment

The public Streamlit dashboard is live at the URL above. The intended production branch is `main`; its actual configured branch must be verified by the Streamlit app owner in app settings. Until PR #3 and #4 are merged and the deployment is verified, the public app must not be assumed to track `main`. With the intended configuration, each merge to `main` triggers redeployment.

One-time setup (done by a repository owner):
1. Sign in at share.streamlit.io with GitHub and authorize access to this repository.
2. Create an app with these settings:
   - repository `jerrylogin/ALY6630-final-nyc`
   - branch `main`
   - main file `dashboard/app.py`
3. Under advanced settings, choose Python 3.12 or later. The app installs `dashboard/requirements.txt`.
4. Confirm the configured branch and entry point in app settings, then verify the five pages and the displayed headline against the merged gold ledger. The live URL is documented above.
5. Configure branch protection for `main` to require a passing CI check and one teammate review (repository administrator). Merge PR #3 before PR #4; the follow-up review branch is based on PR #4.
