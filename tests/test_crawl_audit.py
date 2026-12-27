"""Tests for reproducible crawl-decision audits without network requests."""

import pandas as pd

from src.crawl_audit import CRAWL_AUDIT_COLUMNS, build_crawl_audit, write_crawl_audit


def _inputs(root, match_rows, miss_rows, match_scores=None, miss_scores=None):
    data=root/"data"; output=root/"outputs"
    data.mkdir(); output.mkdir()
    pd.DataFrame(match_rows,columns=["url","sampled_count"]).to_csv(data/"match_log.csv",index=False)
    pd.DataFrame(miss_rows,columns=["url","sampled_count"]).to_csv(data/"miss_log.csv",index=False)
    pd.DataFrame({"target":["builder.us","example.com"]}).to_csv(data/"target_list.csv",index=False)
    if match_scores is None:
        match_scores=[{"url":row[0],"scored_from":"url","reason":"URL-only score"} for row in match_rows]
    if miss_scores is None:
        miss_scores=[{"url":row[0],"scored_from":"url","reason":"URL-only score"} for row in miss_rows]
    pd.DataFrame(match_scores,columns=["url","scored_from","reason"]).to_csv(output/"scored_matches.csv",index=False)
    pd.DataFrame(miss_scores,columns=["url","scored_from","reason"]).to_csv(output/"scored_misses.csv",index=False)
    return data,output


def test_offline_audit_distinguishes_selected_not_attempted_from_skipped(tmp_path):
    data,output=_inputs(
        tmp_path,
        [["builder.us/new-construction/townhomes-for-sale/texas",8]],
        [["example.com/article/8823491",5]],
    )

    audit=build_crawl_audit(data,output)

    assert audit.columns.tolist()==CRAWL_AUDIT_COLUMNS
    assert len(audit)==2
    assert audit.loc[audit.dataset=="matches","crawl_status"].item()=="skipped"
    miss=audit[audit.dataset=="misses"].iloc[0]
    assert miss.crawl_status=="selected_but_not_attempted"
    assert miss.crawl_decision=="eligible"
    assert miss.crawl_eligible=="true"
    assert miss.selected_for_pilot=="true"
    assert miss.actually_attempted=="false"
    assert miss.http_status_code==""
    assert miss.failure_reason==""
    assert miss.cache_status=="not_checked"
    assert set(audit.record_basis)=={"current_offline_decision"}


def test_audit_uses_only_saved_success_and_failure_evidence(tmp_path):
    data,output=_inputs(
        tmp_path,
        [["example.com/article/8823491",8],["example.com/article/8823492",7]],
        [],
        match_scores=[
            {"url":"example.com/article/8823491","scored_from":"crawl","reason":"rescored"},
            {"url":"example.com/article/8823492","scored_from":"crawl_failed","reason":"Crawling failed (robots_unavailable_http_503); retained URL score."},
        ],
    )

    audit=build_crawl_audit(data,output)

    assert audit.loc[0,"crawl_status"]=="crawled_successfully"
    assert audit.loc[0,"cache_status"]=="not_recorded"
    assert audit.loc[1,"crawl_status"]=="crawling_failed"
    assert audit.loc[1,"failure_reason"]=="robots_unavailable_http_503"
    assert audit.loc[1,"http_status_code"]=="503"
    assert audit.record_basis.tolist()==["saved_scored_output","saved_scored_output"]


def test_writer_emits_source_aligned_csv_and_actual_counts(tmp_path):
    data,output=_inputs(
        tmp_path,
        [["builder.us/new-construction/townhomes-for-sale/texas",8]],
        [["example.com/article/8823491",5]],
    )

    summary=write_crawl_audit(data,output)
    saved=pd.read_csv(output/"crawl_audit.csv",dtype=str,keep_default_na=False)

    assert summary["rows"]==2
    assert summary["historical_per_url_outcomes_included"]==0
    assert len(saved)==2
    assert saved.url.tolist()==[
        "builder.us/new-construction/townhomes-for-sale/texas",
        "example.com/article/8823491",
    ]


def test_pilot_audit_separates_eligibility_selection_attempts_and_outcomes(tmp_path):
    data,output=_inputs(
        tmp_path,
        [["example.com/article/8823491",8], ["example.com/home-buying/guide",7]],
        [["builder.us/new-construction/texas",6]],
    )
    summary=write_crawl_audit(data,output)

    assert summary["selected_for_pilot"] <= 100
    assert summary["actually_attempted"] == 0
    assert summary["successfully_crawled"] == 0
    assert summary["failed"] == 0
    assert summary["blocked"] == 0
    assert summary["selected_but_not_attempted"] == summary["selected_for_pilot"]
