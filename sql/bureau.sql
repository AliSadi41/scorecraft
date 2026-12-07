-- Credit bureau history: one row per applicant (SK_ID_CURR).
-- Monthly statuses are first aggregated per bureau loan, then per applicant,
-- so that the join never multiplies rows.
-- STATUS: '0' = no delay, '1'..'5' = days-past-due bucket, 'C' = closed, 'X' = unknown.
-- 'C' and 'X' carry no delinquency information: they are left out of both the
-- worst bucket and the denominator of the late-month share.
WITH monthly AS (
    SELECT
        SK_ID_BUREAU,
        MAX(CASE WHEN STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER)
                 WHEN STATUS = '0' THEN 0 END)                  AS max_dpd_bucket,
        COUNT(*) FILTER (WHERE STATUS IN ('1', '2', '3', '4', '5')) AS late_months,
        COUNT(*) FILTER (WHERE STATUS NOT IN ('C', 'X'))            AS known_months
    FROM read_parquet('{parquet_dir}/bureau_balance.parquet')
    GROUP BY SK_ID_BUREAU
)
SELECT
    b.SK_ID_CURR,
    COUNT(*)                                                AS BUR_N_LOANS,
    COUNT(*) FILTER (WHERE b.CREDIT_ACTIVE = 'Active')      AS BUR_N_ACTIVE,
    SUM(b.AMT_CREDIT_SUM_DEBT)                              AS BUR_SUM_DEBT,
    SUM(b.AMT_CREDIT_SUM)                                   AS BUR_SUM_CREDIT,
    SUM(b.AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(b.AMT_CREDIT_SUM), 0) AS BUR_DEBT_CREDIT_RATIO,
    MAX(b.CREDIT_DAY_OVERDUE)                               AS BUR_MAX_OVERDUE_DAYS,
    SUM(b.AMT_CREDIT_SUM_OVERDUE)                           AS BUR_SUM_OVERDUE,
    MAX(b.DAYS_CREDIT)                                      AS BUR_DAYS_LAST_CREDIT,
    MAX(m.max_dpd_bucket)                                   AS BUR_MAX_DPD_BUCKET,
    SUM(m.late_months) / NULLIF(SUM(m.known_months), 0)     AS BUR_SHARE_MONTHS_LATE
FROM read_parquet('{parquet_dir}/bureau.parquet') AS b
LEFT JOIN monthly AS m USING (SK_ID_BUREAU)
GROUP BY b.SK_ID_CURR
