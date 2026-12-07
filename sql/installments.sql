-- Repayment history of previous credits: one row per applicant.
-- DAYS_* are relative to the current application (negative = in the past).
SELECT
    SK_ID_CURR,
    COUNT(*)                                                           AS INST_N,
    AVG((DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT)::INTEGER)               AS INST_SHARE_LATE,
    AVG(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0))             AS INST_MEAN_DAYS_LATE,
    AVG((AMT_PAYMENT < AMT_INSTALMENT)::INTEGER)                       AS INST_SHARE_UNDERPAID
FROM read_parquet('{parquet_dir}/installments_payments.parquet')
GROUP BY SK_ID_CURR
