-- One row per application (train + test). Gender is excluded on purpose:
-- it is a protected attribute and only used later for the fairness report.
WITH app AS (
    SELECT *, 1 AS IS_TRAIN FROM read_parquet('{parquet_dir}/application_train.parquet')
    UNION ALL BY NAME
    SELECT *, 0 AS IS_TRAIN FROM read_parquet('{parquet_dir}/application_test.parquet')
)
SELECT
    * EXCLUDE (CODE_GENDER, DAYS_EMPLOYED),
    -- 365243 days (~1000 years) is the dataset's code for "not employed / pensioner"
    NULLIF(DAYS_EMPLOYED, 365243)                        AS DAYS_EMPLOYED,
    CAST(DAYS_EMPLOYED = 365243 AS INTEGER)              AS FLAG_EMPLOYED_ANOM,
    -NULLIF(DAYS_EMPLOYED, 365243) / 365.25              AS EMPLOYED_YEARS,
    -DAYS_BIRTH / 365.25                                 AS AGE_YEARS,
    AMT_CREDIT  / NULLIF(AMT_INCOME_TOTAL, 0)            AS CREDIT_INCOME_RATIO,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)            AS ANNUITY_INCOME_RATIO,
    AMT_CREDIT  / NULLIF(AMT_GOODS_PRICE, 0)             AS CREDIT_GOODS_RATIO,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)                  AS CREDIT_TERM,
    (EXT_SOURCE_1 IS NOT NULL)::INTEGER
      + (EXT_SOURCE_2 IS NOT NULL)::INTEGER
      + (EXT_SOURCE_3 IS NOT NULL)::INTEGER              AS EXT_SOURCE_NNULL,
    (COALESCE(EXT_SOURCE_1, 0) + COALESCE(EXT_SOURCE_2, 0) + COALESCE(EXT_SOURCE_3, 0))
      / NULLIF(EXT_SOURCE_NNULL, 0)                      AS EXT_SOURCE_MEAN
FROM app
