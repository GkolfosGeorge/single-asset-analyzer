"""
dev/integrity_dup_202612.py — READ-ONLY (03/12/2026).

integrity_report (b) = 19 rows in 1 ticker: the same (ticker, metric, form,
period_end) under 2+ fiscal years. Which rows, and when did they come in?
inserted_at tells the source:
    19/11            relabel (v0.1.29)
    25/11 – 26/11    XBRL fallback (v0.1.30)
    other dates      the weekly ingest

    python dev/integrity_dup_202612.py
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import pandas as pd
from sqlalchemy import text

from db import get_engine
from fundamentals import XBRL_TAG_MAP
from quality_scores.diagnostics import INTEGRITY_SKIP

SQL = """
WITH base AS (
    SELECT f.ticker, m.name AS metric, ft.name AS form, f.period_start, f.period_end,
           f.fiscal_year, f.fiscal_period, f.value, f.filed_date, f.inserted_at
    FROM fundamentals f
    JOIN metric_lookup m     ON m.id  = f.metric_id
    JOIN form_type_lookup ft ON ft.id = f.form_type_id
    WHERE m.name = ANY(:canon) AND NOT (f.ticker = ANY(:skip)) AND f.period_start IS NOT NULL
), bad AS (
    SELECT ticker, metric, form, period_end FROM base
    GROUP BY 1, 2, 3, 4 HAVING COUNT(DISTINCT fiscal_year) > 1
)
SELECT b.* FROM base b JOIN bad USING (ticker, metric, form, period_end)
ORDER BY b.ticker, b.metric, b.period_end, b.fiscal_year
"""


def main() -> None:
    eng = get_engine()
    with eng.connect() as c:
        d = pd.read_sql(text(SQL), c, params={"canon": list(XBRL_TAG_MAP), "skip": list(INTEGRITY_SKIP)})
    if d.empty:
        print("Καμία διπλή περίοδος.")
        return
    for col in ("period_start", "period_end", "filed_date"):
        d[col] = pd.to_datetime(d[col]).dt.strftime("%Y-%m-%d")
    d["inserted_at"] = pd.to_datetime(d["inserted_at"]).dt.strftime("%Y-%m-%d")
    print(f"Γραμμές: {len(d)} · ομάδες: {d.groupby(['ticker', 'metric', 'form', 'period_end']).ngroups} · "
          f"εταιρείες: {', '.join(d['ticker'].unique())}\n")
    print("Πότε μπήκαν:", ", ".join(f"{k} ({v})" for k, v in d["inserted_at"].value_counts().sort_index().items()))
    print("Χρονιές:", ", ".join(f"{k} ({v})" for k, v in d["fiscal_year"].value_counts().sort_index().items()))
    print()
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        print(d.drop(columns=["ticker"] if d["ticker"].nunique() == 1 else []).to_string(index=False))


if __name__ == "__main__":
    main()
