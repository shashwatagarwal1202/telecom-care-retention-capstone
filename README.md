# Telecom Customer Care and Retention Capstone

## Project overview

This project builds an offline telecom customer-care and retention
workflow using synthetic subscriber and support-ticket data. It covers
data ingestion and cleaning, SQL analysis, statistical testing, churn
modelling, grounded question answering, input guardrails, a Streamlit
care console, and ticket prioritisation.

All data and model/API components used by the capstone are synthetic or
offline stand-ins. The results should therefore be interpreted as
evidence from this project dataset, not as measured performance for a
real telecom operator.

## Trade-off ledger

  ---------------------------------------------------------------------------------------------------
                     \# Alternative         Measured evidence            Decision
                        compared                                         
  --------------------- ------------------- ---------------------------- ----------------------------
                      1 Keep duplicate      3,582 unique tickets were    Deduplicate records using
                        ticket records      retained; 12 duplicate       ticket identity so
                        vs. deduplicate     records were removed. The    pagination overlap does not
                        after paginated     API simulation produced 83   inflate ticket counts.
                        ingestion           calls, 9 rate limits, and 1  
                                            timeout.                     

                      2 Use raw subscriber  Raw validation found 1,255   Use the validated clean
                        records             rows with at least one       dataset for analysis and
                        vs. validated and   violation; the clean stage   retain the cleaning log for
                        cleaned records     had 0 rows with a violation. traceability.
                                            The cleaning run retained    
                                            2,388 subscriber rows.       

                      3 Rely on one SQL     Six reconciliation checks    Keep SQLite as the project
                        engine              passed across the selected   database and use
                        vs. reconcile SQL   queries; q07 also matched    pandas/DuckDB comparisons as
                        outputs with pandas between SQLite, pandas, and  verification rather than
                        and DuckDB          DuckDB.                      replacing the database
                                                                         workflow.

                      4 Simple random       For samples of about 400     Prefer stratified sampling
                        sampling            tickets, city-share TVD was  when city representation
                        vs. stratified and  0.0533 for SRS, 0.0024 for   matters; avoid treating
                        convenience         stratified sampling, and     convenience samples as
                        sampling            0.8276 for convenience       representative.
                                            sampling.                    

                      5 Treat all           Closed-ticket resolution     Report median and
                        observations as     time had mean 26.07 hours,   distribution shape alongside
                        typical vs. inspect median 21.9 hours, and skew  the mean; investigate
                        skew and outliers   2.06. The 1.5-IQR rule       extreme cases rather than
                                            flagged 160 observations.    silently removing them.

                      6 Include             `retention_offer_declined`   Exclude
                        leakage-prone       had AUC 0.9233 and           post-outcome/leakage-prone
                        fields vs. exclude  `cancellation_reason_flag`   fields and use the
                        them from churn     had AUC 1.0 in the leakage   clean-feature model for risk
                        modelling           scan. The clean-feature      scoring.
                                            model had AUC 0.8338.        

                      7 Use the default     At threshold 0.30, the model Use 0.30 when the stated
                        0.50 threshold      produced TP=34 and FP=33,    net-value formula is the
                        vs. select a        with net value ₹23,620. The  decision objective; retain
                        threshold using     maximum F1 in the tested     the 0.20 result as the
                        retention value     table was 0.5181 at          F1-focused alternative.
                                            threshold 0.20.              

                      8 Article-level       Hit@1 was 70.00% for article Choose article chunks at k=3
                        chunks              chunks and 73.33% for window and threshold 0.30 because
                        vs. overlapping     chunks. The selected         the assignment's selection
                        window chunks for   zero-wrong-answer            rule prioritises zero wrong
                        retrieval           configuration was article    answers and then total
                                            chunks, k=3, threshold=0.30. correct answers/refusals.

                      9 Unguarded model     All 14 guard tests passed.   Apply the guard before
                        input               The rate limiter allowed 13  processing and keep rate
                        vs. deterministic   calls and denied 3 for the   limiting as a separate
                        input guardrails    specified timestamp          call-control step.
                                            sequence.                    

                     10 Urgency-only ticket Base churn rate was 0.1386.  Use the risk-aware queue as
                        ordering            The urgency-only queue had   the retention-priority view,
                        vs. urgency         25 distinct subscribers and  while preserving urgency as
                        followed by churn   0.12 churn; the risk-aware   the first ordering
                        risk                queue had 23 distinct        criterion.
                                            subscribers and 0.6087 churn 
                                            (4.39× base). The            
                                            urgency-only queue contained 
                                            17 Low-band tickets.         
  ---------------------------------------------------------------------------------------------------

## Decision memo

The care team should use the risk-aware priority queue as a
retention-priority view, while keeping urgency as the first sorting
criterion. In this project, the urgency-only queue covered 25 distinct
subscribers and had a churn rate of 0.12. The risk-aware queue covered
23 distinct subscribers and had a churn rate of 0.6087, or 4.39 times
the base churn rate of 0.1386. This makes the risk-aware queue a much
stronger way to focus limited retention attention on subscribers with
higher observed churn risk. The model threshold of 0.30 was selected for
the stated net-value calculation, which yielded ₹23,620 in the test
evaluation.

The team should not treat these results as guaranteed outcomes. First,
the data is synthetic, so real customer behaviour may differ. Second,
churn scores depend on feature quality and can be distorted by leakage,
missing data, or changes in customer behaviour. Third, the queue
contains repeated tickets for some subscribers, so ticket count and
subscriber count are not interchangeable; agents should review the
subscriber's full context before acting.
