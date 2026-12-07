"""Tiny synthetic version of the 8 Home Credit tables with hand-checked values.

Applicants
- 100001 (train, TARGET=0): full history in every table.
- 100002 (train, TARGET=1): NO bureau / previous / POS / card / installment rows.
- 100003 (train, TARGET=0): DAYS_EMPLOYED=365243 anomaly, AMT_GOODS_PRICE NULL,
  credit card limit 0, one bureau loan with no bureau_balance rows.
- 100004 (test, no TARGET column): AMT_INCOME_TOTAL = 0.

Expected values used by the feature tests
- application 100001: CREDIT_INCOME_RATIO 2.0, ANNUITY_INCOME_RATIO 0.1,
  CREDIT_GOODS_RATIO 400000/360000, CREDIT_TERM 0.05, EXT_SOURCE_MEAN 0.6, EXT_SOURCE_NNULL 3
- application 100002: EXT_SOURCE_MEAN 0.3, EXT_SOURCE_NNULL 1
- application 100003: DAYS_EMPLOYED NULL, FLAG_EMPLOYED_ANOM 1, CREDIT_GOODS_RATIO NULL,
  EXT_SOURCE_MEAN NULL, EXT_SOURCE_NNULL 0
- application 100004: CREDIT_INCOME_RATIO NULL (income 0), TARGET NULL, IS_TRAIN 0
- application 100005 (test): DAYS_EMPLOYED NULL -> FLAG_EMPLOYED_ANOM 0
- bureau 100001: N_LOANS 2, N_ACTIVE 1, SUM_DEBT 40000, SUM_CREDIT 150000,
  DEBT_CREDIT_RATIO 40000/150000, MAX_OVERDUE_DAYS 10, SUM_OVERDUE 500, DAYS_LAST_CREDIT -300,
  MAX_DPD_BUCKET 1, SHARE_MONTHS_LATE 1/3  (statuses 0,1,C,X,C,0 -> C and X carry no
  delinquency information, so 1 late month of 3 known)
- bureau 100003: N_LOANS 1, SUM_DEBT NULL; its loan has only C/X months ->
  MAX_DPD_BUCKET NULL, SHARE_MONTHS_LATE NULL
- previous 100001: N_APPS 3, N_APPROVED 2, N_REFUSED 1, REFUSED_SHARE 1/3,
  MEAN_APP_CREDIT_RATIO mean(100000/110000, 30000/30000) (refused has AMT_CREDIT 0 -> NULL),
  DAYS_LAST_DECISION -50
- installments 100001: 5 payment rows for 4 installments (installment 2 split in two parts).
  Aggregated per installment first: N 4, SHARE_LATE 0.25, MEAN_DAYS_LATE 1.25,
  SHARE_UNDERPAID 0.25 (per payment row it would wrongly be 0.4 underpaid)
- POS 100001: MAX_DPD 3, MEAN_DPD_DEF 0, N_COMPLETED 1
- credit card 100001: MEAN_UTILIZATION 0.65, MAX_DPD 2, N_MONTHS 2
- credit card 100003: MEAN_UTILIZATION NULL (limit 0), N_MONTHS 1
"""

from pathlib import Path

import numpy as np
import pandas as pd

NA = np.nan

APP_COLS = [
    "SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
]  # fmt: skip


def tables() -> dict[str, pd.DataFrame]:
    train = pd.DataFrame(
        [
            [100001, 0, "Cash loans", "M", "Y", 200000.0, 400000.0, 20000.0, 360000.0,
             -10958, -1000, 0.5, 0.6, 0.7],
            [100002, 1, "Cash loans", "F", "N", 100000.0, 300000.0, 15000.0, 300000.0,
             -12000, -500, NA, 0.3, NA],
            [100003, 0, "Revolving loans", "F", "N", 150000.0, 200000.0, 10000.0, NA,
             -20000, 365243, NA, NA, NA],
        ],
        columns=APP_COLS,
    )  # fmt: skip
    test = pd.DataFrame(
        [[100004, "Cash loans", "M", "Y", 0.0, 100000.0, 5000.0, 100000.0,
          -15000, -2000, 0.4, 0.4, 0.4],
         [100005, "Cash loans", "F", "N", 90000.0, 90000.0, 4500.0, 90000.0,
          -16000, NA, NA, NA, NA]],
        columns=[c for c in APP_COLS if c != "TARGET"],
    )  # fmt: skip
    bureau = pd.DataFrame(
        [
            [100001, 5001, "Active", -300, 100000.0, 40000.0, 0, 0.0],
            [100001, 5002, "Closed", -1500, 50000.0, 0.0, 10, 500.0],
            [100003, 5003, "Active", -100, 20000.0, NA, 0, 0.0],
        ],
        columns=["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT",
                 "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "CREDIT_DAY_OVERDUE",
                 "AMT_CREDIT_SUM_OVERDUE"],
    )  # fmt: skip
    bureau_balance = pd.DataFrame(
        [[5001, 0, "0"], [5001, -1, "1"], [5001, -2, "C"], [5001, -3, "X"],
         [5002, 0, "C"], [5002, -1, "0"], [5003, 0, "C"], [5003, -1, "X"]],
        columns=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
    )  # fmt: skip
    previous = pd.DataFrame(
        [
            [6001, 100001, "Approved", 100000.0, 110000.0, -400],
            [6002, 100001, "Refused", 50000.0, 0.0, -200],
            [6003, 100001, "Approved", 30000.0, 30000.0, -50],
            [6004, 100003, "Approved", 20000.0, 20000.0, -700],
        ],
        columns=["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION",
                 "AMT_CREDIT", "DAYS_DECISION"],
    )  # fmt: skip
    installments = pd.DataFrame(
        [
            [6001, 100001, 1, 1, -100, -105, 1000.0, 1000.0],
            [6001, 100001, 1, 2, -70, -75, 1000.0, 600.0],  # installment 2 paid in two parts,
            [6001, 100001, 1, 2, -70, -70, 1000.0, 400.0],  # on time and in full
            [6001, 100001, 1, 3, -40, -35, 1000.0, 1000.0],
            [6001, 100001, 1, 4, -10, -12, 1000.0, 800.0],
        ],
        columns=["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION",
                 "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
                 "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"],
    )  # fmt: skip
    pos = pd.DataFrame(
        [
            [6001, 100001, -3, "Active", 0, 0],
            [6001, 100001, -2, "Active", 3, 0],
            [6001, 100001, -1, "Completed", 0, 0],
        ],
        columns=["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "NAME_CONTRACT_STATUS",
                 "SK_DPD", "SK_DPD_DEF"],
    )  # fmt: skip
    card = pd.DataFrame(
        [
            [6003, 100001, -2, 5000.0, 10000.0, 0],
            [6003, 100001, -1, 8000.0, 10000.0, 2],
            [6004, 100003, -1, 100.0, 0.0, 0],
        ],
        columns=["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE",
                 "AMT_CREDIT_LIMIT_ACTUAL", "SK_DPD"],
    )  # fmt: skip
    return {
        "application_train": train,
        "application_test": test,
        "bureau": bureau,
        "bureau_balance": bureau_balance,
        "previous_application": previous,
        "POS_CASH_balance": pos,
        "installments_payments": installments,
        "credit_card_balance": card,
    }


def write(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables().items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    return out_dir
