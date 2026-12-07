-- Monthly snapshots of previous POS / cash loans: one row per applicant.
SELECT
    SK_ID_CURR,
    MAX(SK_DPD)                                                        AS POS_MAX_DPD,
    AVG(SK_DPD_DEF)                                                    AS POS_MEAN_DPD_DEF,
    COUNT(DISTINCT SK_ID_PREV) FILTER (WHERE NAME_CONTRACT_STATUS = 'Completed')
                                                                       AS POS_N_COMPLETED
FROM read_parquet('{parquet_dir}/POS_CASH_balance.parquet')
GROUP BY SK_ID_CURR
