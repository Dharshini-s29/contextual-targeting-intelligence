# Production Feedback Loop Design

## Purpose and current status

This document proposes a production design for the AtomicAds contextual-targeting feedback loop. It describes a future system; **the assignment prototype is not deployed in production**.

The prototype reads CSV files, scores URL text with hand-written rules, optionally crawls a small selected set, creates recommendations, and writes reports. Its thresholds have not been calibrated on human-labeled examples.
A historical Step 7 live crawl had six successful pages among 100 attempts, but individual crawl records were not retained. The latest reproducible offline execution has 10,000 URL-only match scores, 10,000 URL-only miss scores, zero retained crawl-score comparisons, and three removal suggestions with no additions. These are prototype observations, not production performance claims.

## Architecture

```mermaid
flowchart LR
    A[Bid request and ad delivery logs] --> B[Ingestion and privacy filters]
    B --> C[Windowed aggregation and sampling]
    C --> D[URL normalization and deduplication]
    D --> E[URL scoring service]
    D --> F[Robots-aware crawl queue]
    F --> G[Content extraction and content scoring]
    E --> H[Evidence aggregation]
    G --> H
    H --> I[Recommendation engine]
    I --> J[Human approval workbench]
    J --> K[Versioned target-list registry]
    K --> L[Deployment adapter]
    L --> M[Ad platform]
    M --> A
    H --> N[Metrics, audit log, and monitoring]
    J --> N
    L --> N
    N --> C
```

The feedback loop runs asynchronously. It must not crawl pages or calculate contextual scores in the latency-sensitive bid request path. The ad platform continues using its active, versioned target list while the batch loop prepares the next candidate version.

### Architecture layers

1. **Data ingestion:** Consume matched and missed decision logs, sampled counts, URL, timestamp, campaign and placement identifiers. Validate schemas, remove or tokenize personal data, and retain only fields needed for contextual analysis.
2. **Processing:** Aggregate counts by normalized URL and time window. Keep matched and missed populations distinct. Deduplicate URLs without erasing query parameters that change page meaning. Store source row counts and data-quality results.
3. **Scoring:** Run the versioned URL parser and rule scorer first. Queue only uncertain or opaque URLs for robots-aware crawling. Store URL score, content score, final score, score explanation, geography evidence, scorer version, and crawl status separately.
4. **Recommendation:** Aggregate evidence by exact target, section, and site. Apply traffic minimums, score thresholds, target-boundary rules, coverage checks, and campaign geography rules. Produce add, remove, or review recommendations with the evidence window and confidence caveats.
5. **Human approval:** Present the proposed target, action, sampled traffic, relevant and irrelevant shares, representative URLs, crawl failures, and the current target-list impact to a media buyer. Require a reason and named reviewer for approval or rejection.
6. **Deployment and monitoring:** Publish an approved target-list version through a deployment adapter. Verify the deployed version, retain the prior version for rollback, and monitor delivery and quality metrics against a control group.

## 1. Scheduling

**Recommendation: run the recommendation cycle weekly.** Daily ingestion and dashboards can identify outages or sudden changes, but target-list changes should wait for a stable seven-day evidence window. A weekly cycle reduces reactions to one-day traffic spikes while still responding within a useful campaign timescale. Monthly review is suitable for broader taxonomy and threshold changes, but it is too slow for routine placement feedback.

Suggested cadence:

- **Continuously or daily:** ingest logs, maintain aggregates, monitor data quality, robots failures, crawl budget, and delivery anomalies.
- **Weekly:** score the latest complete seven-day window, compare it with the previous four weeks, create recommendations, and send them for human review.
- **Monthly:** review human labels, false-positive and false-negative samples, threshold behavior, topic drift, and whether the campaign brief changed.

Do not compare an incomplete window with a complete one. A late-arriving-data allowance should be defined (for example, close a weekly window after a further 24 hours); the exact allowance should be based on observed log delay.

## 2. Thresholds

These are **starting policy thresholds for an experiment**, not calibrated values. Review labeled examples and controlled-test results before treating them as final.

### Additions

- The shared relevance scale remains: **70–100 Relevant**, **40–69 Needs review**, and **0–39 Not relevant**.
- A page-level addition must score at least **70**, have at least **100 sampled impressions in the seven-day window**, and pass a human check of the page and geography.
- A section-level addition must have at least **20 distinct URLs**, at least **1,000 sampled impressions**, and at least **80% of reviewed/scored URLs at 70 or above**. A section that mixes topics should remain at page-level or go to review.
- A site-level addition must have at least **50 distinct URLs**, at least **5,000 sampled impressions**, and at least **90% at 70 or above** across at least two weekly windows. Do not generalize from one article.
- Geographic fit must be explicit enough for the U.S. campaign or confirmed by a reviewer. A real-estate URL alone is not proof of U.S. focus.
- Do not use a high URL score alone to claim the reader is buying in the next 6–18 months. It is a page-topic signal, not an individual intent signal.

### Removals

- Do not remove a target based on one low-scoring URL or one failed crawl.
- A section/site removal candidate should have at least **20 distinct URLs** and **1,000 sampled impressions** in the window, with at least **90% scoring 0–39** and at most **5% scoring 70+**.
- Require evidence across at least **two weekly windows** before removing a high-traffic target, unless a clear safety or geography rule requires faster action.
- Keep removal and replacement separate in the review interface. A broad target with mixed evidence may be narrowed to a section or page list instead of removed wholesale.
- Failed crawls are unknown content, not proof of irrelevance. Retain their URL-only score and show the failure reason.

### Borderline recommendations

Scores from **40 through 69** go to review or a further evidence-gathering queue. They cannot independently trigger an add or remove. If URL information is weak and crawling is allowed, crawl selectively. If crawling is blocked or still inconclusive, collect more traffic and ask a reviewer rather than forcing a binary result.

Minimum traffic thresholds should use sampled impressions and distinct URLs together. High traffic on one duplicated or malformed URL must not satisfy a multi-page section/site threshold. Apply sample weights consistently and show both raw URL counts and weighted traffic.

## 3. Human review

1. The weekly job creates an immutable recommendation batch with a unique ID and evidence-window timestamps.
2. Media buyers see the action, target level, old target-list version, proposed change, score distribution, traffic, positive and negative topic evidence, geography, crawl status, representative URLs, and any conflicting evidence.
3. The buyer chooses **approve**, **reject**, or **request more evidence** and enters a reason. High-impact site-level changes require a second reviewer.
4. Approval creates a candidate target-list version; it does not directly edit the active list.
5. A deployment owner checks the candidate diff and rollout scope. After a successful platform update, the active version ID and deployment receipt are recorded.
6. The buyer can roll back to the previous version if monitoring detects a material quality or delivery problem.

The audit trail should store recommendation ID, campaign ID, evidence-window boundaries, input snapshot references, scorer/taxonomy/config versions, target before and after, action and level, counts and scores, crawl outcomes, reviewer identities, review reasons, timestamps, deployment status, and rollback link. Retain the evidence needed to explain a decision according to the organization’s data-retention policy.

## 4. Safeguards

- **Topic drift:** Version the campaign brief and topic taxonomy. Alert when score distributions, top domains, topic frequencies, geography mix, or human-review disagreement changes sharply. Require review before changing topic weights. Keep a stable, human-labeled audit sample each week.
- **Repeated crawling:** Normalize URLs for cache keys without changing meaning; cache successful content and failures with timestamps, TTLs, response metadata, and content hashes. Use conditional requests when supported. Respect robots.txt, per-domain rate limits, response caps, timeouts, redirect validation, and a global weekly crawl budget. Never retry a blocked URL aggressively.
- **Duplicate targets:** Canonicalize target syntax, apply the exact-or-slash-boundary rule, check both exact duplicates and already-covered additions, and compare against the active and pending target-list versions before approval.
- **Previously reviewed recommendations:** Store approved and rejected targets, decisions, reasons, reviewer, date, campaign version, and evidence version. Suppress an unchanged rejected recommendation for a configurable cooldown period; reopen it only when meaningful evidence or campaign requirements change.
- **False positives and false negatives:** Randomly sample both high-scoring and low-scoring URLs for human review. Include borderline and crawl-failed pages. Track disagreement by topic, domain, geography, and score band. Use reviewer labels to estimate confusion-matrix metrics only after the sample and label process are defined.
- **Operational safety:** No automatic changes to a live target list. Use role-based access, change limits per release, dry-run diffs, staged rollout, alerting, and rollback. Keep the crawl subsystem outside the bid-serving path.

## 5. Measurement

First establish a baseline using a fixed evaluation window and a human-reviewed sample. After a target-list change, compare the treatment against a contemporaneous control that keeps the old list. Where the ad platform permits it, randomize eligible traffic or use matched campaigns/placements with the same geography, budget, creative, and schedule. Avoid comparing different seasons or campaign mixes as if the target change were the only cause.

Report at least:

- **Relevant traffic coverage:** sampled relevant impressions that the active target list matched divided by all sampled relevant impressions. Relevant labels should come from a human-reviewed sample, not the prototype score alone.
- **Irrelevant impressions:** sampled impressions served on human-labeled irrelevant contexts, both as a count and a share of audited impressions.
- **Missed relevant opportunities:** human-labeled relevant miss impressions, grouped by domain and section.
- **Delivery and advertiser outcomes:** eligible reach, viewable impressions, qualified visits, conversions where consent and measurement allow, and cost per qualified outcome.
- **Guardrails:** spend, delivery volume, brand-safety incidents, geography violations, and site/section concentration.

Use confidence intervals and pre-agreed minimum sample sizes when comparing treatment and control. Report the target-list version and exact experiment window. A rise in model score is not, by itself, evidence that advertising performance improved.

## 6. Cost and latency estimate

The assignment gives approximately **100 million bid requests** with **20% matched** and **80% missed**. The period is unspecified, so the following is an **illustrative weekly-volume assumption**. If 100 million is a daily volume, multiply the weekly event counts below by seven; the percentages do not change.

### Illustrative batch sizing assumptions

1. Total weekly bid requests: 100,000,000.
2. Matched requests: `100,000,000 × 20% = 20,000,000`.
3. Missed requests: `100,000,000 × 80% = 80,000,000`.
4. Sample **0.1% from each population**: 20,000 matched samples plus 80,000 missed samples = **100,000 sampled request records**.
5. Assume aggregation/deduplication leaves **10% unique URLs**: about **10,000 URL records**. This 10% is a planning assumption and must be replaced with a measured deduplication ratio.
6. Score those 10,000 URL records locally. Assume **10%** need a crawl decision and a **70% cache-hit rate**: 1,000 selected candidates × 30% cache misses = about **300 page fetches**. These two rates are planning assumptions, not prototype measurements.
7. At the crawler’s current 1 request per second per domain, a 300-fetch budget is not a 300-second end-to-end guarantee: robots checks, per-domain distribution, retries, network latency, and blocked sites affect wall time. The production system should set a crawl budget and deadline, then measure actual latency.

If a compact aggregated sample record averages an assumed **300 bytes**, 100,000 records are about **30 MB before indexes and storage overhead**. If each page response is capped at an assumed **1 MB**, 300 page fetches have a **300 MB upper bound** of response bodies per weekly window; actual responses may be smaller, and robots requests add modest overhead. These are capacity-planning examples, not measured costs or provider bills.

Sampling and URL aggregation avoid retaining or rescoring all 100 million raw requests. URL scoring is local and should be batch processed. Caching prevents repeated page downloads. Selective crawling sends only uncertain URLs to the fetch queue. Domain-level rate limiting spreads work safely over time. Keep raw event logs in the existing analytics platform where possible and export only aggregated URL counts to this loop.

The 100 million events should not become 100 million synchronous scoring calls. The production ad server should use a compact, precompiled target-list structure and the active version; it should not perform HTTP requests, page extraction, or recommendation logic during bidding. Establish actual batch compute, storage, and latency budgets with a load test against representative URL cardinality and traffic bursts before launch.

## 7. Prototype versus proposed production system

| Area | Current assignment prototype | Proposed production system |
|---|---|---|
| Inputs | Local CSV files | Validated event streams and windowed aggregates |
| Scoring | Hand-weighted URL rules plus limited page text | Versioned rules/models evaluated against ongoing human labels |
| Crawling | Requests/BeautifulSoup; assignment cap and small selected sample | Distributed queue with persistent cache, budgets, domain policy, retries, monitoring, and lifecycle controls |
| Recommendations | CSV rows with initial thresholds | Versioned recommendations with multi-window evidence, approval workflow, and duplicate/coverage checks |
| Human review | Manual inspection of generated files | Audited workbench with approvals, rejections, reviewer notes, and rollback |
| Deployment | No ad-platform deployment | Controlled target-list version deployment with verification and rollback |
| Measurement | Descriptive distributions; no ground truth | Human-reviewed relevance samples and controlled campaign experiments |
| Scale | 10,000-row assignment CSVs | Designed for sampled and aggregated data from much larger request volumes |

The prototype is useful for exploring data, rules, crawler behavior, and output contracts. It does not provide production infrastructure, calibrated thresholds, a human-labeling program, platform integration, an experiment system, or evidence of production performance.
