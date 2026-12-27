# Technical Interview Questions

1. Why does the scorer begin at a base score and add or subtract topic weights?
2. Why are home-buying and new-construction indicators weighted more strongly than general design terms?
3. How does the scorer avoid overvaluing a single keyword, and where can keyword traps still occur?
4. Why are uncertain-geography URLs capped at the review band?
5. What is the difference between a relevance score and a probability?
6. How does the parser distinguish meaningful numeric terms from numeric IDs and dates?
7. What conditions cause a URL to be selected for crawling, and why are high-confidence URLs skipped?
8. How does the crawler handle robots.txt failures, rate limits, redirects, timeouts, and response-size limits?
9. Why does a failed crawl preserve the URL-only score and use `scored_from=crawl_failed`?
10. What content can Requests and BeautifulSoup miss, and how could that affect scoring?
11. How does the target matcher enforce exact matching or a slash-delimited prefix and choose the longest match?
12. How are sampled impressions used to rank recommendation evidence, and what can they not tell us?
13. Why were no target additions recommended from the current miss scores?
14. Why are score-band percentages not accuracy, precision, or recall?
15. What evidence and controlled experiment would you require before deploying a target-list change?
