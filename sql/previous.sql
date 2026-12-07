-- Previous applications at Home Credit: one row per applicant.
SELECT
    SK_ID_CURR,
    COUNT(*)                                                       AS PREV_N_APPS,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')      AS PREV_N_APPROVED,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Refused')       AS PREV_N_REFUSED,
    PREV_N_REFUSED / PREV_N_APPS                                   AS PREV_REFUSED_SHARE,
    AVG(AMT_APPLICATION / NULLIF(AMT_CREDIT, 0))                   AS PREV_MEAN_APP_CREDIT_RATIO,
    MAX(DAYS_DECISION)                                             AS PREV_DAYS_LAST_DECISION
FROM read_parquet('{parquet_dir}/previous_application.parquet')
GROUP BY SK_ID_CURR
