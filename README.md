# Contextual Targeting Intelligence

**An Explainable AI System for Contextual Relevance Scoring, Target Auditing, and Missed Opportunity Discovery**

## 1. Project Overview

Contextual Targeting Intelligence is a Python-based AI/ML system designed to evaluate webpage URL relevance for contextual advertising campaigns.

The system analyzes existing target URLs, identifies potentially irrelevant placements, discovers relevant missed opportunities, and generates recommendations to improve contextual targeting decisions.

It combines URL-based relevance scoring, selective webpage analysis, explainable AI techniques, and human-in-the-loop review.

> **Project status:** Baseline scoring, auditing, recommendation generation, and selective crawling are part of the existing implementation. Advanced experimental scoring, explainability enhancements, and dashboard features will be documented according to their verified implementation status.

## 2. Problem Statement

Contextual advertising campaigns depend on placing advertisements alongside content relevant to the campaign's objectives.

However, existing target lists may contain irrelevant pages, while potentially valuable pages may remain undiscovered.

The challenge is to build a system that can:

- Evaluate the relevance of URLs at scale.
- Identify irrelevant existing placements.
- Discover relevant missed opportunities.
- Reduce unnecessary webpage crawling.
- Explain the reasoning behind scoring decisions.
- Support human review before recommendations are applied.

## 3. Project Objectives

- Develop a URL-first relevance scoring mechanism.
- Assign relevance scores between 0 and 100.
- Audit existing matched URLs.
- Identify relevant URLs from missed traffic.
- Generate actionable targeting recommendations.
- Use selective crawling when URL information is insufficient.
- Introduce explainable scoring and evidence analysis.
- Support human review and feedback.
- Provide visual insights through an interactive dashboard.
- Design a scalable feedback workflow for high-volume advertising environments.

## 4. System Architecture

The system follows a modular pipeline:

1. Input data ingestion.
2. URL normalization and parsing.
3. Baseline relevance scoring.
4. Selective crawling when required.
5. Match auditing.
6. Miss mining.
7. Recommendation generation.
8. Explainability and evidence analysis.
9. Human review and feedback.
10. Dashboard-based visualization.

The original scoring and recommendation pipeline is maintained separately from optional experimental enhancements.

*Architecture diagram to be added after the implementation is finalized.*

## 5. Input Data and Output Files

### Input datasets

| Dataset | Description |
|---|---|
| `target_list.csv` | Existing campaign target URLs |
| `match_log.csv` | URLs currently recorded as matched |
| `miss_log.csv` | URLs recorded as missed |

### Generated outputs

| Output | Purpose |
|---|---|
| `scored_matches.csv` | Relevance scores for matched URLs |
| `scored_misses.csv` | Relevance scores for missed URLs |
| `recommendations.csv` | Suggested targeting changes |
| Evidence sidecars | Supporting scoring evidence, where implemented |
| Human feedback ledger | Human review decisions, where implemented |

## 6. Baseline Scoring Methodology

The baseline scoring engine evaluates URL characteristics using weighted relevance indicators.

The scoring process considers:

- URL hostname and domain context.
- URL paths and page slugs.
- Relevant topic indicators.
- Irrelevant topic indicators.
- Positive and negative contextual signals.

Each URL receives a relevance score from 0 to 100.

| Score range | Classification |
|---|---|
| 70–100 | Relevant |
| 40–69 | Review |
| 0–39 | Not Relevant |

The baseline scorer is designed to provide an initial relevance assessment using URL-level evidence.

## 7. Advanced Experimental Scoring

An optional experimental scoring layer is being developed to explore more sophisticated relevance analysis.

Potential techniques include:

- Weighted topic-based relevance signals.
- TF-IDF-based text relevance.
- Domain and URL-path context.
- Positive and negative evidence analysis.
- Additional page-content evidence when available.

Experimental scores will be kept separate from baseline scores to support comparison without silently changing the original scoring pipeline.

## 8. Explainable AI

The explainability layer aims to make scoring decisions understandable rather than presenting only a numerical score.

It will provide, where supported by actual scoring evidence:

- Final relevance score.
- Positive relevance indicators.
- Negative relevance indicators.
- Evidence contributing to the decision.
- Source of evidence, such as URL or page content.
- Explanation of the resulting relevance classification.

Only evidence genuinely available from the scoring process will be displayed. Feature contributions will not be fabricated or inferred from a summary reason.

## 9. Confidence and Evidence Analysis

The system will distinguish relevance from evidence strength.

A URL can receive a high relevance score while still having limited supporting information.

Evidence analysis will consider factors such as:

- Availability of meaningful URL information.
- Presence of relevant contextual indicators.
- Availability of page-content evidence.
- Conflicting or insufficient signals.
- Whether the decision relies only on URL-level information.

Evidence strength is not a calibrated probability that a prediction is correct.

## 10. Human-in-the-Loop

Human review is intended to complement automated scoring.

Reviewers will be able to:

- Approve a recommendation.
- Reject a recommendation.
- Change a relevance classification.
- Mark a URL as requiring further review.
- Record comments and explanations.

Human decisions will be stored separately from the original scoring outputs.

This creates a feedback dataset that can support future evaluation and improvements while retaining human oversight.

## 11. Interactive Dashboard

A Streamlit and Plotly-based dashboard is planned to provide visual access to the system's results.

Planned visualizations include:

- Overall relevance score distribution.
- Relevant, review, and not-relevant URL counts.
- Match and miss analysis.
- URL-level scoring explanations.
- Positive and negative evidence.
- Baseline versus experimental score comparison.
- Human review statistics.
- AI-versus-human assessment analysis.
- Recommendation summaries.

Dashboard capabilities will be updated according to the features actually implemented and tested.

## 12. Responsible Crawling and Operational Safeguards

The system uses selective crawling to avoid unnecessary webpage requests.

Its crawling design includes:

- Respecting website robots.txt rules.
- A maximum request rate of one request per second per domain.
- Descriptive user-agent identification.
- Response caching.
- Timeout and failure handling.
- Recording crawl attempts and outcomes.
- A shared pilot selection limit of 100 URLs across match and miss datasets.

Offline execution should not trigger HTTP requests.

## 13. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, where implemented |
| Web crawling | Requests, BeautifulSoup |
| Visualization | Streamlit, Plotly |
| Testing | Pytest |
| Data storage | CSV and other verified project storage components |
| Development | VS Code, Git, GitHub, Codex |

## 14. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/<your-username>/contextual-targeting-intelligence.git
cd contextual-targeting-intelligence
```

### Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**macOS/Linux**
```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python main.py
```

### Run tests

```bash
pytest -q
```

### Launch the dashboard

```bash
streamlit run <verified-dashboard-entrypoint>
```

*The execution commands and paths will be aligned with the final repository structure.*

## 15. Testing and Results

Testing covers:

- URL normalization and parsing.
- Relevance scoring.
- Match and miss processing.
- Recommendation generation.
- Selective crawl eligibility and pilot selection.
- Domain and section quotas.
- Crawl failure handling.
- Offline execution.
- Explainability and evidence generation.
- Human feedback recording.
- Dashboard data validation.

Final results, test counts, output row counts, and pilot audit statistics will be added after the final implementation and regression tests.

No accuracy improvement will be claimed without an appropriate labelled evaluation dataset.

## 16. Limitations and Future Scope

### Current limitations

- URL-only scoring cannot establish the full meaning of a webpage.
- Relevance scores do not directly establish a user's purchase intent.
- URL information alone cannot reliably establish audience geography.
- Dynamic or JavaScript-heavy pages may not provide extractable content.
- No validated accuracy claim can be made without ground-truth labels.
- Human review is required before applying important targeting changes.

### Future scope

- Evaluation using human-labelled datasets.
- Calibration of scoring thresholds.
- Improved semantic relevance analysis.
- More advanced contextual models.
- Continuous human-feedback evaluation.
- Performance and load testing for large-scale advertising systems.
- Further optimization of crawling cost and processing latency.

## 17. Responsible Use

This project is designed as a decision-support system. Automated scores and recommendations should assist, not replace, human judgment. Recommendations should be reviewed before being applied to a live advertising campaign.

---

**Developed as an AI/ML internship assignment.**
