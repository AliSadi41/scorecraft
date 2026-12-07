-- Monthly credit card snapshots: one row per applicant.
-- Utilization is NULL (not infinite) when the limit is 0.
SELECT
    SK_ID_CURR,
    AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0))              AS CC_MEAN_UTILIZATION,
    MAX(SK_DPD)                                                        AS CC_MAX_DPD,
    COUNT(*)                                                           AS CC_N_MONTHS
FROM read_parquet('{parquet_dir}/credit_card_balance.parquet')
GROUP BY SK_ID_CURR
