-- Repayment history of previous credits: one row per applicant.
-- DAYS_* are relative to the current application (negative = in the past).
-- One installment can be paid in several rows (partial payments), so payments are
-- first summed per installment; otherwise every partial row would look "underpaid".
WITH per_installment AS (
    SELECT
        SK_ID_CURR,
        MIN(DAYS_INSTALMENT)                AS due_day,
        MAX(DAYS_ENTRY_PAYMENT)             AS last_payment_day,
        MAX(AMT_INSTALMENT)                 AS amount_due,
        COALESCE(SUM(AMT_PAYMENT), 0)       AS amount_paid
    FROM read_parquet('{parquet_dir}/installments_payments.parquet')
    GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                   AS INST_N,
    AVG((last_payment_day > due_day)::INTEGER)                 AS INST_SHARE_LATE,
    AVG(GREATEST(last_payment_day - due_day, 0))               AS INST_MEAN_DAYS_LATE,
    AVG((amount_paid < amount_due)::INTEGER)                   AS INST_SHARE_UNDERPAID
FROM per_installment
GROUP BY SK_ID_CURR
