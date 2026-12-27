# Contextual Targeting Intelligence

### An Explainable AI System for Contextual Relevance Scoring, Target Auditing and Missed Opportunity Discovery

**Contextual Targeting Intelligence** is a Python-based AI/ML system designed to evaluate webpage relevance for contextual advertising campaigns. It analyzes URL patterns, identifies potentially irrelevant existing placements, discovers relevant missed opportunities and generates actionable targeting recommendations.

The system combines URL-first relevance scoring, selective webpage crawling, match auditing, miss mining and an Explainable AI layer to support transparent and evidence-based contextual targeting decisions.

**Project:** AtomicAds AI/ML Internship Assignment  
**Domain:** Artificial Intelligence and Machine Learning  
**Language:** Python

---

# Table of Contents

1. Project Overview
2. Problem Statement
3. Objectives
4. Key Features
5. System Architecture
6. Architecture Components and Data Flow
7. Baseline Scoring Methodology
8. Explainable AI and Evidence Analysis
9. Selective Crawling and Compliance
10. Match Auditor and Miss Miner
11. Recommendation Engine
12. Advanced Experimental Scoring
13. Human-in-the-Loop
14. Technology Stack
15. Project Structure
16. Installation and Setup
17. Running the Application
18. Input Dataset Specifications
19. Output CSV Specifications
20. Explainability Sidecar Specifications
21. Configuration and Customization
22. Testing and Validation
23. Security and Privacy
24. Production Feedback Loop
25. Limitations and Future Improvements
26. Repository and Author

---

# 1. Project Overview

Contextual Targeting Intelligence addresses the challenge of identifying webpages that are contextually relevant to an advertising campaign.

For a homebuilder advertising campaign, relevant content may include:

- Home buying and selling.
- New construction and floor plans.
- Mortgage and home financing.
- Housing market information.
- Home design and renovation.
- Kitchens, landscaping and outdoor living.
- Relocation and neighbourhood guides.

The system processes three input datasets:

| Dataset | Description |
|---|---|
| `target_list.csv` | Existing advertising targets |
| `match_log.csv` | URLs that matched existing targets |
| `miss_log.csv` | URLs that did not match existing targets |

It evaluates URL relevance, audits existing placements, identifies missed opportunities and generates recommendations for improving targeting coverage.

An additional Explainable AI layer provides supporting evidence behind relevance decisions instead of presenting scores as unexplained outputs.

# 2. Problem Statement

Contextual advertising campaigns depend on selecting webpages that align with campaign objectives.

However, existing targeting lists may contain irrelevant placements, while potentially valuable webpages may remain undiscovered.

This creates two major challenges:

**Existing placement quality:** Identifying irrelevant URLs currently associated with existing advertising targets.

**Missed opportunity discovery:** Finding relevant URLs that are not currently covered by the targeting configuration.

The objective is to develop a modular and explainable system that evaluates URL relevance, selectively retrieves additional webpage evidence when necessary and generates recommendations while maintaining transparency and human oversight.

# 3. Objectives

- Develop a URL-first relevance scoring mechanism.
- Assign relevance scores between 0 and 100.
- Audit existing matched URLs.
- Discover relevant URLs from missed traffic.
- Generate actionable targeting recommendations.
- Reduce unnecessary webpage crawling.
- Introduce Explainable AI for transparent scoring decisions.
- Analyze evidence strength and uncertainty.
- Investigate advanced experimental scoring techniques.
- Support human review and future feedback-driven improvements.
- Design a scalable production feedback workflow.

# 4. Key Features

| Feature | Description |
|---|---|
| URL Preprocessing | Normalizes URLs and extracts hostname and path information. |
| Baseline Scoring | Evaluates relevance using weighted topic indicators. |
| Match Auditor | Identifies potentially irrelevant existing placements. |
| Miss Miner | Discovers potentially relevant missed URLs. |
| Selective Crawling | Retrieves additional webpage evidence for selected URLs. |
| Recommendation Engine | Generates targeting improvement recommendations. |
| Explainable AI | Identifies actual matched signals and scoring contributions. |
| Evidence Analysis | Evaluates supporting evidence and uncertainty. |
| Offline Validation | Tests processing without requiring live webpage requests. |
| Experimental Scoring | Provides a separate foundation for advanced scoring experiments. |

# 5. System Architecture

The project follows a modular pipeline architecture. The baseline scoring and recommendation components remain separate from additional explainability and experimental analysis layers.

## 5.1 Architecture Diagram



<img width="1488" height="2004" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/6a481758-e51e-4f6e-902c-7d35888a0dff" />


## 5.2 Architecture Design Principles

**Modularity:** Each major responsibility is separated into individual components.

**Baseline preservation:** Additional capabilities should not silently alter the existing scoring formula or recommendation behaviour.

**Evidence traceability:** Scoring decisions should be connected to actual signals and supporting evidence.

**Controlled crawling:** Webpage retrieval should be selective and subject to defined restrictions.

**Offline validation:** Scoring, explanation generation and automated tests should operate without unnecessary network requests.

**Extensibility:** Experimental scoring, visualization and human feedback can be added as separate layers.

# 6. Architecture Components and Data Flow

## 6.1 Input Processing Layer

Loads the target list, match log and miss log datasets.

The input processor prepares the data for URL normalization and subsequent relevance analysis.

## 6.2 URL Preprocessing Layer

Normalizes URLs and extracts:

- Hostname and domain information.
- URL path components.
- Page slug tokens.
- Relevant textual indicators.
- Available geographical evidence.

## 6.3 Baseline Scoring Engine

Evaluates URL relevance using positive and negative topic indicators and produces a score between 0 and 100.

## 6.4 Match Auditor

Analyzes existing matched URLs and identifies potentially irrelevant placements.

## 6.5 Miss Miner

Analyzes unmatched URLs to discover potentially relevant content opportunities.

## 6.6 Selective Crawling Layer

Selects eligible URLs for additional webpage analysis while respecting crawling restrictions and resource limits.

## 6.7 Recommendation Engine

Combines match and miss analysis to generate suggested targeting improvements.

## 6.8 Explainability Layer

Generates evidence-based explanations, weighted contributions and evidence-strength indicators without changing the baseline scoring formula.

## 6.9 Output Layer

Generates the required scored CSV files, recommendations and additional explanation sidecars.

# 7. Baseline Scoring Methodology

The baseline scoring engine evaluates webpage relevance using URL-derived evidence.

## 7.1 URL Feature Extraction

The system extracts:

- Hostname and domain information.
- URL path components.
- Page slug tokens.
- Positive topic indicators.
- Negative topic indicators.
- Available geographical evidence.

## 7.2 Weighted Topic Signals

The scorer uses positive and negative topic indicators.

**Positive indicators** represent subjects related to the campaign, such as home buying, new construction, mortgages and home improvement.

**Negative indicators** represent unrelated subjects, such as recipes, entertainment, sports and unrelated commercial content.

The scoring engine combines these signals according to its configured weights and rules.

## 7.3 Relevance Classification

| Score Range | Classification | Interpretation |
|---|---|---|
| 70–100 | Relevant | Strong relevance indicators |
| 40–69 | Review | Ambiguous or mixed evidence |
| 0–39 | Not Relevant | Weak or negative relevance indicators |

The resulting score represents URL-level relevance, not the probability of a user purchasing a home.

## 7.4 Baseline Preservation

The original scoring engine remains the reference implementation.

Additional experimental scoring and explainability components are designed to operate separately so that existing scoring outputs and recommendation behaviour remain consistent.

# 8. Explainable AI and Evidence Analysis

A major enhancement to the project is the Explainable AI module.

Instead of displaying only a numerical relevance score, the system generates supporting evidence to explain how the scoring decision was reached.

## 8.1 Explanation Components

The explanation sidecars contain information including:

- Original URL score.
- Final score and classification.
- Actual matched positive phrases.
- Actual matched negative phrases.
- Weighted scoring contributions.
- Domain and URL path information.
- Evidence source.
- Evidence-strength level.
- Human-readable explanation.

## 8.2 Weighted Contributions

The explainer derives scoring contributions from the existing scorer's matched signals, configured weights and geographical rules.

It validates that the reconstructed score matches the original scorer's score.

If the reconstructed score differs from the original score, validation fails rather than silently generating an inconsistent explanation.

## 8.3 Evidence Strength

The system uses three evidence-strength levels:

| Level | Interpretation |
|---|---|
| High | Strong and sufficiently supported evidence |
| Medium | Partial evidence or some uncertainty |
| Low | Limited evidence, conflicting signals or insufficient supporting information |

Evidence strength considers:

- Token coverage.
- Topic specificity.
- Supporting evidence and corroboration.
- Conflicting signals.
- Geographical evidence.
- Extracted-content quality.
- Crawl failures.

**Important:** Evidence strength is not a calibrated statistical confidence or a probability that a classification is correct.

## 8.4 Explanation Sidecars

Two additional output files are generated:

- `match_explanations.csv`
- `miss_explanations.csv`

Each contains 10,000 aligned records in the latest reported validation run.

The original required scored CSV schemas remain unchanged.

# 9. Selective Crawling and Compliance

Crawling every URL would introduce unnecessary network requests and processing overhead.

The project therefore uses a selective crawling approach to retrieve additional evidence only for eligible and selected URLs.

## 9.1 Crawling Workflow

1. Evaluate URL-level evidence.
2. Identify URLs eligible for additional analysis.
3. Rank eligible URLs by selection priority.
4. Apply pilot limits and quotas.
5. Check crawling permissions.
6. Retrieve selected webpages.
7. Extract relevant page content.
8. Cache responses where applicable.
9. Record successful and failed attempts.
10. Preserve URL-only scoring when crawling fails.

## 9.2 Crawling Safeguards

| Safeguard | Purpose |
|---|---|
| robots.txt | Respect website crawling restrictions. |
| Descriptive User-Agent | Identify the crawler appropriately. |
| Domain rate limit | Maximum one request per second per domain. |
| Response caching | Avoid unnecessary repeated retrieval. |
| Timeouts | Prevent indefinite waiting for responses. |
| Failure tracking | Record inaccessible or unsuccessful requests. |
| URL validation | Restrict retrieval to supported HTTP(S) URLs. |

## 9.3 Shared Pilot Selection

The system uses a shared pilot selector across the match and miss datasets.

The selection process maintains:

- A hard maximum of 100 URLs combined.
- Domain quotas.
- Domain-section quotas.
- Priority-based selection.
- Separate tracking of eligible, selected, attempted and completed URLs.

## 9.4 Offline Execution

The latest reported explainability run was performed using existing URL scoring information.

No live HTTP requests were made, and no URLs were attempted during that run.

Explanation generation therefore does not require additional webpage retrieval.

# 10. Match Auditor and Miss Miner

## 10.1 Match Auditor

The Match Auditor examines URLs already associated with existing targets.

Its purpose is to identify potentially irrelevant placements and provide evidence supporting target removal or narrowing recommendations.

It uses relevance scores, explanations and associated targeting information to support the audit process.

## 10.2 Miss Miner

The Miss Miner examines URLs that did not match existing targets.

Its purpose is to identify relevant content opportunities that may be missing from the current targeting configuration.

It helps identify potential additions to the existing targeting list.

## 10.3 Separate Analysis

Match auditing and miss mining are treated as separate analytical tasks.

Their outputs remain independently available for downstream recommendation generation and validation.

# 11. Recommendation Engine

The recommendation engine converts match-auditing and missed-opportunity findings into suggested targeting changes.

## 11.1 Recommendation Actions

Potential recommendation actions include:

- **Remove:** Suggest removing an irrelevant targeting entry.
- **Add:** Suggest adding a relevant missed targeting opportunity.
- **Narrow:** Suggest refining an overly broad targeting entry.

The actual available actions and decision rules are determined by the implemented recommendation logic.

## 11.2 Recommendation Levels

Recommendations can be associated with different targeting levels:

| Level | Description |
|---|---|
| Domain | Entire website or domain |
| Section | A particular website section |
| Page | An individual webpage |

## 11.3 Recommendation Evidence

Recommendation analysis can consider:

- Relevance scores.
- Number of associated URLs.
- Sampled traffic volume.
- Existing target relationships.
- Match and miss evidence.
- Supporting reasons.

The recommendation engine remains separate from experimental scoring and explainability enhancements.

Recommendations are suggestions for review and should not be automatically applied without appropriate approval.

# 12. Advanced Experimental Scoring

An optional experimental scoring layer is intended to investigate richer text-based relevance signals.

Potential enhancements include:

- TF-IDF-based text relevance.
- Weighted topic indicators.
- Positive and negative evidence analysis.
- URL context and available page-content signals.
- Baseline-versus-experimental score comparison.

The experimental scoring layer is designed to remain separate from the baseline scorer.

Experimental scores must not silently replace baseline scores or modify the original recommendation logic.

Accuracy improvements will only be claimed if supported by an appropriate labelled evaluation dataset.

**Implementation status:** Under development until the experimental scorer and comparison tests are verified.

# 13. Human-in-the-Loop

Human review is an important part of the proposed system.

Automated relevance scores and recommendations should support human decision-making rather than replace it.

## 13.1 Proposed Review Workflow

Reviewers should be able to:

- Approve or reject a recommendation.
- Agree or disagree with an AI classification.
- Mark a URL as requiring additional evidence.
- Record review comments.
- Provide corrected labels.

## 13.2 Feedback Management

Reviewed feedback can be stored separately in a persistent feedback ledger.

This information can support:

- Future scoring evaluation.
- Threshold refinement.
- Human-versus-AI comparison.
- Identification of recurring classification errors.
- Future model improvements.

Human feedback should not automatically modify scoring weights without an explicit evaluation and approval process.

**Implementation status:** The persistent review interface and feedback workflow are planned enhancements until verified in the repository.

# 14. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy (where used) |
| Web Requests | Requests |
| HTML Parsing | BeautifulSoup |
| Testing | Pytest |
| Development Environment | Visual Studio Code |
| Version Control | Git and GitHub |
| Experimental NLP | TF-IDF / Scikit-learn (experimental stage) |
| Visualization | Streamlit and Plotly (planned dashboard) |

# 15. Project Structure

The following is a representative structure based on the known project components. The final tree should be synchronized with the actual repository before publication.

```text
contextual-targeting-intelligence/
│
├── src/
│   ├── explainability.py
│   ├── match_auditor.py
│   ├── miss_miner.py
│   ├── output_generator.py
│   ├── url_parser.py
│   ├── relevance_scorer.py
│   ├── crawler.py
│   ├── content_extractor.py
│   ├── cache_manager.py
│   ├── pilot_selection.py
│   └── ...
│
├── tests/
│   ├── test_explainability.py
│   ├── test_output_generator.py
│   ├── test_pilot_selection.py
│   └── ...
│
├── outputs/
│   ├── scored_matches.csv
│   ├── scored_misses.csv
│   ├── recommendations.csv
│   ├── match_explanations.csv
│   └── miss_explanations.csv
│
├── docs/
│   └── technical_writeup.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

# 16. Installation and Setup

## 16.1 Prerequisites

- Python 3.x compatible with the project's dependencies.
- Git.
- A code editor such as Visual Studio Code.
- The three required assignment input datasets.

## 16.2 Clone the Repository

```bash
git clone https://github.com/Dharshini-s29/contextual-targeting-intelligence.git
```

Navigate into the project directory:

```bash
cd contextual-targeting-intelligence
```

## 16.3 Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

## 16.4 Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 16.5 Configure Input Data

Place the required assignment CSV files in the input directory specified by the project configuration.

The original assignment datasets should not be included in the public repository.

# 17. Running the Application

The pipeline should be executed using the actual entry point and configuration supported by the repository.

### Run the pipeline

Use the project's configured pipeline entry point and documented arguments to process the input datasets and generate the required output files.

### Run automated tests

```bash
python -m pytest -v
```

### Run a specific test module

```bash
python -m pytest tests/test_explainability.py -v
```

### Run the dashboard

A dashboard execution command should be documented here once the Streamlit dashboard is implemented and its actual entry-point file is confirmed.

**Execution note:** The exact pipeline command and input/output paths must be confirmed against the current source code before this README is published. No unsupported command-line arguments are assumed.

# 18. Input Dataset Specifications

The system processes three input datasets.

## 18.1 target_list.csv

| Column | Description |
|---|---|
| `target` | Existing targeting URL or target pattern |

Contains the existing website, section or page targets used for contextual matching.

## 18.2 match_log.csv

| Column | Description |
|---|---|
| `url` | Observed webpage URL |
| `sampled_count` | Associated sampled traffic count |

Contains URLs that matched existing targeting entries.

## 18.3 miss_log.csv

| Column | Description |
|---|---|
| `url` | Observed webpage URL |
| `sampled_count` | Associated sampled traffic count |

Contains URLs that did not match existing targeting entries.

# 19. Output CSV Specifications

The system produces three required assignment outputs.

## 19.1 scored_matches.csv

| Column | Description |
|---|---|
| `url` | Scored URL |
| `score` | Relevance score |
| `scored_from` | Evidence source |
| `reason` | Scoring explanation |
| `matched_target` | Matched targeting entry |

## 19.2 scored_misses.csv

| Column | Description |
|---|---|
| `url` | Scored URL |
| `score` | Relevance score |
| `scored_from` | Evidence source |
| `reason` | Scoring explanation |

## 19.3 recommendations.csv

| Column | Description |
|---|---|
| `target` | Recommended targeting entry |
| `action` | Suggested action |
| `level` | Recommendation level |
| `score` | Supporting relevance score |
| `url_count` | Number of URLs represented |
| `sampled_count` | Associated sampled traffic |
| `reason` | Recommendation justification |

The required assignment output schemas are preserved independently of the explanation sidecars.

# 20. Explainability Sidecar Specifications

The explainability module generates two additional files.

| File | Description |
|---|---|
| `match_explanations.csv` | Detailed explanations for matched URLs |
| `miss_explanations.csv` | Detailed explanations for missed URLs |

The explanation records include the following information:

| Information | Purpose |
|---|---|
| Original score | Score from the baseline scorer |
| Final score | Score associated with the final classification |
| Classification | Relevant, Review or Not Relevant |
| Positive phrases | Actual matched positive signals |
| Negative phrases | Actual matched negative signals |
| Weighted contributions | Contributions derived from scorer rules |
| Domain | URL hostname information |
| Path | URL path information |
| Evidence source | Source of supporting evidence |
| Evidence strength | High, Medium or Low |
| Explanation | Human-readable description |

The exact column names and data types should be taken from the generated CSV files.

These sidecars provide detailed explanations without changing the required scored output schemas.

# 21. Configuration and Customization

The system's scoring and crawling behaviour may depend on configuration values defined in its source files or configuration directory.

Important settings to document and maintain include:

- Positive and negative topic weights.
- Relevance classification thresholds.
- Crawl eligibility rules.
- Maximum pilot selection size.
- Per-domain and domain-section quotas.
- Request rate limits.
- Timeout and caching settings.
- Input and output paths.

Configuration values should be modified only after understanding their effect on scoring, crawling and output consistency.

The shared pilot selection limit must remain bounded by the combined maximum of 100 URLs across match and miss datasets.

# 22. Testing and Validation

The project uses automated tests to verify scoring behaviour, data processing, output generation, crawling controls and explainability.

## 22.1 Latest Reported Validation

| Validation | Result |
|---|---|
| Full automated test suite | 101 passed |
| Match explanation records | 10,000 |
| Miss explanation records | 10,000 |
| Explanation alignment | Passed |
| Baseline score regression checks | Passed |
| Recommendation output | 3 rows preserved |
| Offline HTTP requests | 0 |

## 22.2 Baseline Regression Checks

The following baseline scores remained unchanged:

`54, 89, 0, 40, 69`

The explainability module validates that reconstructed contributions agree with the existing scorer.

## 22.3 Pipeline Validation

The validation process checks:

- Input dataset processing.
- URL normalization.
- Scoring consistency.
- Match and miss output generation.
- Recommendation output preservation.
- Explanation sidecar alignment.
- Shared pilot selection limits.
- Offline execution behaviour.
- Crawling failure handling.

## 22.4 Accuracy Limitations

No labelled ground-truth dataset has been used to establish classification accuracy.

Therefore, reported test results demonstrate implementation and consistency checks, not measured predictive accuracy.

# 23. Security and Privacy

The project should follow responsible data handling practices.

- Original assignment datasets should remain private.
- Credentials and API keys must not be committed.
- Environment files containing secrets should be excluded using `.gitignore`.
- Public repository contents should be reviewed before publishing.
- Temporary files and local cache data should be excluded where appropriate.
- Crawling should respect robots.txt and configured request limits.
- External webpages should not be accessed unnecessarily.

The public repository should contain the source code, documentation, tests and safe sample data only.

# 24. Production Feedback Loop

The proposed production feedback loop consists of the following stages:

1. Ingest fresh match and miss logs.
2. Normalize and process incoming URLs.
3. Apply baseline relevance scoring.
4. Select uncertain URLs for additional evidence collection.
5. Audit existing matched placements.
6. Discover relevant missed opportunities.
7. Generate targeting recommendations.
8. Present recommendations for human review.
9. Store reviewed decisions and feedback.
10. Monitor subsequent targeting performance using new data.

For a production environment processing approximately 100 million bid requests, batch processing, efficient URL lookup, caching and selective crawling are important design considerations.

Potential production considerations include:

- Processing throughput.
- Scoring latency.
- Storage requirements.
- Cache hit rate.
- Crawl request volume.
- Infrastructure and operational cost.
- Monitoring and failure recovery.

Actual throughput, latency and infrastructure costs must be established through benchmarking and load testing before production-scale performance claims are made.

# 25. Limitations and Future Improvements

## 25.1 Current Limitations

- URL-only scoring cannot fully understand webpage meaning.
- URL evidence cannot reliably establish user purchase intent.
- Geographical relevance may remain uncertain when explicit location evidence is unavailable.
- Crawling can fail because of inaccessible pages, robots restrictions or extraction limitations.
- Classification accuracy has not been measured against labelled ground truth.
- Production-scale throughput and cost have not yet been benchmarked.

## 25.2 Future Improvements

- Complete and validate advanced experimental scoring.
- Compare baseline and experimental scoring using labelled data.
- Develop an interactive Streamlit and Plotly dashboard.
- Implement a persistent Human-in-the-Loop review workflow.
- Collect reviewed labels for evaluation.
- Improve semantic page-content analysis.
- Evaluate scoring thresholds and evidence quality.
- Conduct performance and scalability testing.
- Introduce monitoring and feedback-driven evaluation.

# 26. Repository and Author

**GitHub Repository:**

[Contextual Targeting Intelligence](https://github.com/Dharshini-s29/contextual-targeting-intelligence)

**Project:** AtomicAds AI/ML Internship Assignment

**Author:** Dharshini S.  
**Degree:** B.Tech – Artificial Intelligence and Machine Learning  
**Institution:** Rajalakshmi Engineering College

---

*Contextual Targeting Intelligence aims to make contextual advertising decisions more transparent, evidence-based and reviewable through modular relevance scoring, selective crawling and Explainable AI.*
