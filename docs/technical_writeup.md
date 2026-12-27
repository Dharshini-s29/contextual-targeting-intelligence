# AtomicAds Contextual Feedback Loop — Technical Summary

## Method and crawl decision

This prototype scores page context for a U.S. homebuilder; it does not infer an individual’s 6–18 month purchase intent. URL scoring starts at 20. Home buying/selling adds 32, new construction/floor plans 30, mortgages 25, market/local topics 18, and home design/renovation 20. A second positive topic group adds 5; negative categories subtract 22–36. Geography adjusts the score, and uncertain geography or limited URL information caps it at 69. Scores are rule-based, not probabilities or calibrated classifications.

Separate match/miss explanation sidecars expose the actual matched phrases and weighted contributions, geography adjustment, cap, source, and final band. A High/Medium/Low evidence-strength label summarizes token coverage, topic specificity/corroboration, conflicts, geography, and available crawl text. It is not a relevance probability or calibrated confidence. The original score formula and required scored CSV schemas are unchanged.

An optional `src.experimental_scorer` experiment writes a separate `experimental_scores.csv`. It combines configurable positive/negative campaign-topic weights, small hostname/section/content-quality adjustments, a corroboration bonus and conflict penalty, and a weighted TF-IDF contrast between URL or supplied crawl text and campaign topic descriptions. Its scores are clipped to 0–100 and are not probabilities. It is outside the offline baseline pipeline and recommendation path; no accuracy gain is claimed without human labels.

The local Streamlit/Plotly dashboard reads baseline scores, experimental scores, recommendation outputs, and XAI sidecars. It shows distributions, score disagreements and their recorded components, match/miss rows, and evidence-strength counts. Reviewers can approve, reject, request further review, optionally override a classification, and comment. Each decision is appended with UTC time and reviewer to a separate CSV ledger; it does not alter scores or recommendations. Dashboard tests block HTTP requests, and the UI has no crawl action.

Crawl geography is classified as explicitly U.S., explicitly non-U.S., unknown, or mixed/conflicting. Explicit non-U.S. URLs are excluded unless U.S. geography evidence is present. Too few meaningful tokens, opaque routes, conflicting positive/negative signals, and scores from 40–69 are prioritized; unknown geography by itself is only a low-priority sampling category. Match and miss candidates share one configurable pilot budget: at most 100 total, 10 per domain, and 5 per domain/section, ordered by priority then sampled traffic. Either audit path recomputes selection from both logs. The crawler checks robots.txt, rate-limits by domain, uses bounded HTTP requests, and does not bypass restrictions.
**Historical live run (Step 7):** 100 selected URLs were accounted for as attempts; six succeeded and 94 failed or were blocked. Causes included unavailable robots.txt, blocked pages, unsafe redirects, and insufficient/rendered content; 9,471 other selected candidates were outside the cap. Individual historical per-URL records were not retained.
**Current offline execution:** all 20,000 scored rows use `scored_from=url`; the current evaluation has zero retained crawl-score comparisons. The audit reports 19,712 eligible URLs, 100 selected for the capped pilot, and 0 attempted. The 100 selected were high-priority: 59 had too few meaningful tokens, 29 had opaque paths, and 12 had conflicting topic signals (one also had an uncertain score). It records 19,900 as skipped, including 19,612 eligible but not selected by pilot limits. There were 0 successful, failed, or blocked attempts and 0 historical per-URL outcomes included. These are selection counts, not crawl outcomes.

## Sanity checks and findings

The saved URL-only match audit has 10,000 rows: 0 Relevant, 317 Needs review (3.17%), and 9,683 Not relevant (96.83%). Every URL matched a target under the exact-or-slash-prefix rule. `realtor.com` was the largest broad target: 8,624 URLs and 161,102 sampled impressions; none scored Relevant and 29 were in review. Because match scores are URL-only and weights are not calibrated, this is a strong investigation signal rather than proof that the site is irrelevant.

The current deterministic offline miss audit has 10,000 rows and 108,392 total sampled impressions: 0 Relevant, 22 Needs review (0.22%), and 9,978 Not relevant (99.78%). Large groups included Yahoo entertainment (305 URLs, 3,358 sampled impressions), Yahoo news (290, 3,154), and Dailymotion video (267, 2,858). Negative signals reduced keyword traps: a celebrity URL containing “townhouse” scored 22 after its celebrity signal offset the home-related signal. The current evaluation has zero retained URL/content comparisons. Score-band shares are not accuracy, precision, or recall; no labeled ground truth exists.

Recommendations contain three removals and no additions: `remax.ca` (51 URLs, 689 impressions), `realtor.ca` (14, 225), and `rightmove.co.uk` (9, 320). These were explicit non-U.S. targets with no Relevant-scored matches. No miss URL scored 70+, so additions were not supported.

## Production feedback loop and scale

The proposed system runs weekly recommendations from daily aggregates. It scores URLs first, selectively crawls uncertain pages, aggregates evidence by page/section/site, and sends versioned recommendations to media buyers. Approval, rejection, deployment, and rollback are audited. Controlled treatment/control experiments and human-labeled samples are needed before claiming improvement. The architecture and safeguards are detailed in [`production_design.md`](production_design.md); the prototype is not deployed.

For an illustrative **weekly** 100 million requests, assume 20 million matches and 80 million misses. Sampling 0.1% from each produces 100,000 records. Assuming 10% unique URLs gives 10,000 URL records. If 10% need crawling and cache hits are 70%, about 300 page fetches remain. At a 1 MB response cap, that is at most about 300 MB of page bodies, excluding robots responses. These are planning assumptions, not measured costs; if 100 million is daily traffic, multiply event counts by seven. Aggregation, caching, and selective crawling keep the loop off the bid-serving path.

## What another week could improve

1. Create a stratified human-labeled URL sample, including high, low, borderline, crawl-failed, and keyword-trap examples; then measure classification behavior honestly.
2. Review broad-target cases such as `realtor.com` to identify false negatives and refine geography/topic indicators only against reviewed evidence.
3. Persist crawl cache and structured crawl-score comparisons, investigate robots/redirect failures, and measure unique-URL and cache-hit rates.
4. Test threshold sensitivity and run a controlled target-list experiment before deployment recommendations become operational policy.

The experimental engine and dashboard are review tools only. Saved score distributions, dashboard comparisons, and reviewer feedback are not ground-truth evaluation; score changes must not be described as accuracy gains.

Final validation: `pytest -q` passed all 120 tests. `main.py --validate-only` accepted the saved 10,000-row match and miss files, the three-row recommendation file, and the 20,000-row crawl audit (100 selected for the pilot, zero attempts). Baseline score files remained URL-only; the evaluation retained zero crawl-score comparisons. Streamlit AppTest loaded the dashboard and navigated all pages while HTTP requests were blocked.
