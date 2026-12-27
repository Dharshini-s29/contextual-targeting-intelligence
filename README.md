# AtomicAds Contextual Targeting Feedback Loop

## Project overview

This repository contains a reproducible Python prototype for auditing contextual ad-target lists for a U.S. homebuilder campaign. It compares pages where ads were shown (`match_log.csv`) with pages where ads could have shown but did not (`miss_log.csv`), estimates page-topic relevance from URLs, selectively inspects some page content, and produces target-list recommendations for human review.

The prototype is an internship assignment and is **not deployed in production**. Its hand-written relevance weights are not calibrated against a human-labeled validation set. A score is a rule-based topic signal, not a probability and not proof that a person intends to buy a home within 6–18 months.

## Problem statement and campaign brief

The advertiser is a large U.S. homebuilder selling newly built single-family homes and townhomes. The campaign aims to reach people planning to buy a home in the next 6–18 months.

Relevant page topics include home buying/selling, new construction, floor plans, mortgage financing, housing-market news, local real estate, relocation, design/decor, renovation, kitchens, and outdoor living. Negative signals include recipes, shopping/gifts, celebrity/entertainment, sports, gaming, politics/crime, weather, commercial real estate, and rental-only content. Geography is the United States.

The system evaluates **page context**. It does not identify individual people or infer a person's actual purchase timeline.

## Technology stack

- Python 3.12
- Pandas and NumPy for CSV processing and aggregation
- Requests and BeautifulSoup for conservative static-page crawling and text extraction
- Matplotlib for score-distribution histograms
- Streamlit and Plotly for the local review dashboard
- pytest for deterministic unit tests
- scikit-learn and tqdm are included in the environment requirements but are not needed by the current rule-based scoring path

## Architecture

```mermaid
flowchart TD
    A[Assignment CSV inputs] --> B[Data loading and exploration]
    B --> C[URL parsing]
    C --> D[Rule-based URL scoring]
    D --> X[Optional TF-IDF experimental scoring]
    D --> E[Match audit]
    D --> F[Miss mining]
    F --> G[Selective crawler and cache]
    G --> H[Content extraction and content scoring]
    E --> I[Target recommendation engine]
    F --> I
    I --> J[Output validation]
    J --> K[Evaluation report and histogram]
    E --> L[Explanation sidecars]
    F --> L
    D --> L
    X --> M[Separate experimental comparison]
    L --> N[Offline Streamlit dashboard]
    M --> N
    N --> O[Append-only reviewer feedback ledger]
```

`main.py` runs the reproducible batch pipeline offline. It does not make web requests. The crawler is available as a separate, explicit workflow and obeys robots.txt, rate limits, timeouts, response-size limits, and redirect checks.

The optional experimental scorer runs separately from the baseline batch and recommendation path. The Streamlit dashboard reads local score files and explanation sidecars only. It does not initiate crawling or call external services; reviewer decisions are written to a separate append-only CSV ledger.

## Folder structure

```text
atomicads_contextual_feedback/
├── data/                 # target_list.csv, match_log.csv, miss_log.csv
├── docs/                 # production design and submission write-up
├── notebooks/            # optional exploration
├── outputs/              # generated CSVs, reports, and plots
├── src/                  # reusable modules
├── tests/                # pytest unit tests
├── main.py               # full offline pipeline entry point
├── requirements.txt
└── README.md
```

## Installation

Use Python 3.12. From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, open the `atomicads_contextual_feedback` folder and choose `.venv` with **Python: Select Interpreter** if it is not selected automatically. Machine-specific `.vscode` settings are ignored by Git, so select the interpreter on each workstation. On macOS/Linux, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`.

The three input CSV files must be present under `data/` with these columns:

- `target_list.csv`: `target`
- `match_log.csv`: `url`, `sampled_count`
- `miss_log.csv`: `url`, `sampled_count`

## Execution commands

Run the complete deterministic pipeline from the project root:

```powershell
python main.py
```

This rebuilds URL-only match/miss scores from the input CSVs, creates recommendations, validates the files, and refreshes evaluation artifacts. It makes no external requests. To check existing output files without replacing them:

```powershell
python main.py --validate-only
```

To run tests:

```powershell
python -m pytest -q
```

Launch the local dashboard from the project root:

```powershell
streamlit run dashboard/app.py
```

It reads `outputs/` by default. Use the sidebar path field to select another local output directory. No crawling occurs from the dashboard. Run `python -m src.experimental_scorer` first if `experimental_scores.csv` is absent; score comparison and the reviewer form require that optional file.

To invoke individual tools:

```powershell
python -m src.output_generator --rebuild-offline
python -m src.evaluation --output-dir outputs
python -m src.miss_miner --crawl-selected --max-crawls 100
```

The last command makes live requests for selected URLs. Use it only when a live crawl is intended; robots restrictions and crawler safeguards still apply. The live crawl output is not exactly reproducible because page contents and site availability can change. The offline pipeline is reproducible from the CSV inputs and code versions.

## Modules

| Module | Responsibility |
|---|---|
| `data_loader.py` | Loads and validates the three assignment CSV files. |
| `data_exploration.py` | Creates the descriptive data-quality report without labeling pages relevant or irrelevant. |
| `url_parser.py` | Extracts domains, paths, and cleaned meaningful URL tokens. |
| `relevance_scorer.py` | Applies weighted positive/negative topic rules and geography caps; combines URL and content scores when content exists. |
| `experimental_scorer.py` | Optional offline experiment that writes separate weighted-topic and TF-IDF scores to `outputs/experimental_scores.csv`; it never changes baseline scores or recommendations. |
| `dashboard_data.py` | Validates and joins saved baseline scores, experimental scores, explanations, recommendations, and feedback for the dashboard. It performs local file reads only. |
| `reviewer_feedback.py` | Validates and appends human decisions to `outputs/reviewer_feedback.csv`; it does not update score or recommendation files. |
| `explainability.py` | Writes per-URL score-contribution, evidence, context, and evidence-strength sidecars; it checks reconstructed scores against the existing scorer. |
| `crawler.py` | Makes crawl decisions and performs robots-aware, rate-limited, bounded HTTP requests. |
| `content_extractor.py` | Removes common page chrome and extracts readable headings and paragraphs from static HTML. |
| `cache_manager.py` | Caches crawl successes and failures with timestamps and configurable expiry. |
| `match_auditor.py` | Scores match-log URLs and selects the longest target matching exact URL or slash-delimited descendants. |
| `miss_miner.py` | Scores missed URLs and groups them by domain and first descriptive section. |
| `recommender.py` | Produces cautious add/remove suggestions with evidence counts and target coverage checks. |
| `evaluation.py` | Reports descriptive score statistics, histograms, crawl-score changes, and example URLs. |
| `output_generator.py` | Rebuilds or validates required output schemas and target matching. |
| `main.py` | Runs the full offline workflow and prints a final execution summary. |
| `dashboard/app.py` | Provides local score comparisons, XAI visualizations, match/miss review, recommendations, and feedback entry/history. |

## Scoring methodology

The URL scorer starts at 20. Strong home-buying signals add 32 points; new construction/floor-plan signals add 30; mortgages/financing add 25; housing-market and relocation signals add 18; home design/renovation signals add 20. A second positive topic group adds 5 corroboration points. Negative indicators subtract topic-specific weights (roughly 22–36 points). Geography adds a small U.S. signal adjustment or subtracts points for a non-U.S. suffix. Uncertain geography or insufficient URL information caps the score at 69.

Scores are clamped to 0–100 and mapped to 70–100 Relevant, 40–69 Needs review, and 0–39 Not relevant. The values are interpretable rules, not calibrated probabilities. A keyword trap can still happen; the reason field exposes matched positive/negative topics.

### Optional experimental scorer

Run `python -m src.experimental_scorer` to create `outputs/experimental_scores.csv` for match and miss URLs. This command is separate from `main.py`, performs no HTTP requests, reads baseline scores only for comparison, and does not modify `scored_matches.csv`, `scored_misses.csv`, or recommendations. To include previously saved crawl text, pass `--content-file path\to\content.csv` with columns `dataset,row_index,url,text`; dataset values are `matches` or `misses`, and row indices start at 1. The sidecar must align exactly with the original URL at that row.

The experimental formula is `clip(20 + positive topic weights - negative topic weights + 5 for two or more positive categories - 5 for positive/negative conflict + hostname adjustment (+/-3) + first-section adjustment (+/-2) + content-quality adjustment (-2/0/+2) + round(20 * (weighted positive TF-IDF similarity - weighted negative TF-IDF similarity)), 0, 100)`. Topic and context weights are configurable with `ExperimentalScoringSettings` in Python. Default positive category weights are 25, 22, 18, 18, 12, 15, 9, 10, 8, and 10; negative weights are 22, 20, 24, 24, 18, 20, 20, and 25 in the category order defined in `src/experimental_scorer.py`. TF-IDF compares URL/content terms with campaign-topic phrase descriptions using unigram/bigram cosine similarity. Similarity is lexical evidence, not a probability. The score is exploratory: categories, phrase lists, weights, and section heuristics need human review, and no accuracy improvement is claimed without labeled validation data.

The dashboard joins experiment and baseline rows by dataset, row index, and original URL. It flags a disagreement when the classification changes or the absolute score delta meets the selected threshold (15 points by default). The displayed reason includes the score difference and experimental evidence components. This is a review aid, not a winning-model decision.

## Explainability and evidence strength

The rule scorer remains the source of the baseline score. Separate `match_explanations.csv` and `miss_explanations.csv` sidecars show the original URL score, final classification, domain and path, matched positive and negative phrases, actual topic-weight contributions, geography adjustment, corroboration bonus, caps, evidence source, and a human-readable explanation. The explainer uses the current rule weights and matched indicators and raises an error if the reconstructed component score disagrees with the scorer. It does not add columns to the scored CSVs or change recommendations.

Each sidecar also contains an evidence-strength label: High, Medium, or Low. This label is based on meaningful token count, specific and independent topic groups, topic conflicts, geography evidence, extraction quality, and crawl failure/missing-content details. It describes evidence quality only. It is not statistical confidence, a probability, or a second relevance score. A failed crawl lowers evidence strength while preserving the URL-only score. For a successful crawl, detailed content contributions are included only when the extracted text is available in memory during that scoring run.

### Human review workflow

On the dashboard's **Review & history** page, a reviewer selects a URL, sees baseline and experimental evidence, and records `approve`, `reject`, or `further_review`. A corrected classification is optional and comments are supported. Each submission appends one timestamped row with reviewer identity and both scores to `outputs/reviewer_feedback.csv`; previous decisions remain intact. Feedback is available for later analysis but does not retrain a model, change scores, regenerate recommendations, or overwrite original outputs.

## Crawling methodology

The crawler classifies geography as explicitly U.S., explicitly non-U.S., unknown, or mixed/conflicting. Explicit non-U.S. URLs are excluded unless the URL also provides U.S. geography evidence. Unknown geography by itself enters only a low-priority sampling pool; it does not make a direct crawl decision. Too few meaningful tokens, opaque paths, conflicting positive/negative topics, and uncertain scores receive higher priority. Match and miss candidates are combined before selection under one global budget of at most 100 URLs, 10 per domain, and 5 per domain/section, ordered by priority and then sampled traffic. Running either audit path separately recomputes that same combined selection from both available input logs. Before fetching a page, the crawler checks robots.txt and fails conservatively when permission cannot be established. It uses a descriptive User-Agent, one-request-per-second-per-domain pacing, timeouts, a response-size limit, HTTP(S)-only validation, and safe redirect checks. Requests/BeautifulSoup do not execute JavaScript. Failed or blocked pages retain their URL-only score and use `scored_from=crawl_failed`.

Historical live crawl (Step 7): 100 selected miss-log URLs were attempted; 6 succeeded and 94 failed or were blocked. The remaining 9,471 selected miss candidates were outside that run's cap. These are historical aggregate counts only: individual pilot crawl records were not retained. In the current offline run, the audit recomputes decisions for 20,000 URLs: 19,712 are eligible for consideration, 100 are selected for the pilot, and none are attempted. The 100 are marked `selected_but_not_attempted`; 19,900 have `crawl_status=skipped`, including 19,612 eligible URLs excluded by the total or diversity quotas. There are 0 current successes, failures, or blocked attempts, and 0 historical per-URL outcomes in this audit. All current match and miss rows remain `scored_from=url`.

## Outputs

| File | Contents |
|---|---|
| `outputs/scored_matches.csv` | `url, score, scored_from, reason, matched_target` |
| `outputs/scored_misses.csv` | `url, score, scored_from, reason` |
| `outputs/recommendations.csv` | `target, action, level, score, url_count, sampled_count, reason` |
| `outputs/match_explanations.csv` / `miss_explanations.csv` | Per-row score breakdown, matched evidence, URL context, source, evidence-strength reasons, and decision explanation. These are sidecars; the required score-file schemas remain unchanged. |
| `outputs/experimental_scores.csv` | Optional experimental-only scores, topic contributions, TF-IDF similarities, context adjustments, baseline comparison, and evidence source. Not consumed by recommendation generation. |
| `outputs/reviewer_feedback.csv` | Created only when a reviewer submits feedback in the dashboard; append-only local history with timestamp, decision, optional corrected classification, and comment. |
| `outputs/data_summary.txt` | Input shapes, missing/duplicate checks, domains, URL lengths, and URL patterns. |
| `outputs/miss_group_summary.csv` / `miss_domain_summary.csv` | Miss inventory counts and sampled traffic grouped by section/domain. |
| `outputs/score_distribution.png` | Match/miss score histograms. |
| `outputs/evaluation_report.txt` | Descriptive statistics and interpretation limits. |
| `outputs/example_analysis.csv` | Borderline, irrelevant, keyword-trap, opaque, and high-score example slot. |
| `outputs/final_execution_summary.json` | Output-validation checks and row/source counts. |
| `outputs/crawl_audit.csv` | Per-URL current crawl decision, reason, status, available HTTP/failure/cache fields, and score provenance. It does not reconstruct unavailable historical pilot outcomes. |

The required scored CSVs preserve original URL strings and row order. Scores are integer values in 0–100. `scored_from` is `url`, `crawl`, or `crawl_failed`.

## Evaluation methodology

The evaluation reports mean, median, sample standard deviation, and score-band percentages. The current offline evaluation has **zero retained crawl-score comparisons**, because the current score files are URL-only. An earlier historical live-crawl run had six successful pages, but its per-URL outcomes and component-score records are not retained in the current outputs. Band shares describe rule outputs; they are **not** accuracy, precision, or recall. No human-labeled ground-truth set is provided.

## Known limitations

- Rule weights and score thresholds have not been calibrated against human-reviewed examples.
- URL wording may omit relevant context or contain misleading keywords; geography can be unclear.
- The crawl sample is capped and may be blocked, paywalled, too large, or JavaScript-rendered.
- The match audit is URL-only; the miss crawl sample is not random.
- Recommendation and score changes should be reviewed by a media buyer; they are not automatic deployment instructions.
- Results are not evidence of individual purchase intent or campaign lift.
- The CSV feedback ledger is suitable for a local prototype; it does not provide multi-user locking, authentication, or centralized audit storage.
- Dashboard filtering and evidence plots summarize saved artifacts; they do not validate scoring against ground truth.

## Production design

See [`docs/production_design.md`](docs/production_design.md) for proposed scheduling, thresholds, human review, safeguards, measurement, architecture, and explicitly assumed scale estimates. It describes a future design, not deployed infrastructure.
