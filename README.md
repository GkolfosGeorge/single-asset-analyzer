# single-asset-analyzer

Point-in-time valuation and quality scoring for one US stock, built on SEC
EDGAR fundamentals. It answers three questions without opening Yahoo Finance:

1. **Is it cheap or expensive?** Against its own 10-year history *and* against its industry peers.
2. **Is the company healthy?** Piotroski F-Score plus 🚩 red flags.
3. **Can the numbers be trusted?** Every metric is checked against Yahoo on a random sample, with known limits written down (see [Accuracy](#accuracy)).

Its main consumer is the daily mean-reversion mail, where each flagged stock
gets a short valuation card. The card text is **Greek by design** (the mail is
in Greek); this README translates every line.

> Information, not a trading signal and not investment advice.

---

## How it fits together

```
SEC EDGAR (companyfacts API + each filing's own XBRL)
        │  weekly ingest, Monday 06:00 UTC  (daily-market-data → trading-shared-data)
        ▼
Neon Postgres: table `fundamentals`  (one row per metric × period × filing form, point-in-time by filed_date)
        │
        ├─► this repo, valuation/ + quality_scores/
        │       ├─ quick.py         → the card in the daily mail   (mean-reversion-scanner)
        │       ├─ peer_table.py    → peer_data/peer_yields.csv   (weekly job, Saturday)
        │       └─ snapshot.py      → the full analysis in single_asset_analyzer.ipynb
        └─► prices: Yahoo Finance (daily close, today's market cap)
```

| Repo | Role |
|---|---|
| [shared-data-layer](https://github.com/GkolfosGeorge/shared-data-layer) (`trading-shared-data`) | SEC parser, database access (`db.get_engine`), ticker lists. Pinned by tag, never `@main`. |
| daily-market-data | Scheduled jobs; the weekly fundamentals ingest writes the database. |
| mean-reversion-scanner | The daily mail; calls `valuation.quick` for each stock it sends. |
| **single-asset-analyzer** (this) | Valuation, peers, quality scores, the card. |

---

## The card

What one stock looks like in the mail (S&P Global, 26/11/2026):

```
💰 🟡 Μικτή εικόνα   P/E 28 · EV/EBIT 19 (φθηνή) · FCF 3.9%
🏷️ Κλάδος: Financial Data & Stock Exchanges (9): P/E στο μέσο · EV/EBIT φθηνή · FCF στο μέσο
📈 Κέρδη +26% σε 1 χρόνο · μέρισμα 0.8%
🩺 Υγεία 7/9   Κερδοφορία ✓✓✓✓ · Χρέος/ρευστότητα ✗✗✓ · Αποδοτικότητα ✓✓
   ✗ χρέος ↑ · ρευστότητα ↓
```

In English: *mixed picture: P/E 28 (normal for it), EV/EBIT 19 (cheap for it),
FCF yield 3.9% (normal) · industry of 9 companies: P/E mid, EV/EBIT cheap, FCF
mid · earnings +26% in a year, dividend 0.8% · health 7 of 9: more debt and
lower liquidity than last year.*

### 💰 Valuation against its own history

Three metrics, each compared with the stock's **own daily values over the last 10 years**:

| Metric | Built from | Cheap means |
|---|---|---|
| P/E | price ÷ diluted EPS of the last four quarters (TTM) | low P/E |
| EV/EBIT | (market cap + debt − cash) ÷ operating income TTM | low EV/EBIT |
| FCF | (operating cash flow − capex) TTM ÷ market cap | high yield |

Each metric gets a percentile: the share of past days that were *more
expensive* than today. `(φθηνή)` = cheap = cheaper than at least 75% of its own
past days; `(ακριβή)` = expensive = 75% of past days were cheaper. Extremes say
so: `(φθηνότερη 10ετίας)` = cheapest in 10 years, `(ακριβότερη 10ετίας)` =
dearest. A company with less history (a 2024 spin-off) says `από το 2024`
(since 2024) instead of "10 years".

The colour is a vote of the metrics that exist:

| Card | English | Rule |
|---|---|---|
| 🟢 Φθηνή για τα δικά της δεδομένα | cheap by its own standards | a strict majority cheap, none expensive |
| 🔴 Ακριβή για τα δικά της δεδομένα | expensive by its own standards | a strict majority expensive, none cheap |
| 🟡 Κοντά στα συνηθισμένα της | near its usual levels | all normal |
| 🟡 Μικτή εικόνα | mixed picture | anything else (disagreement is informative: MSFT 2026 had normal P/E and EV/EBIT but its dearest FCF yield in 10 years) |
| ⚪ Χωρίς ιστορικό για σύγκριση · `P/E ≈ 34 (χωρίς ιστορικό)` | no history to compare with | only today's P/E exists (V, BRK-B, see limits) |
| ⚪ Αποτίμηση μη διαθέσιμη | valuation not available | e.g. losses and no other metric |

### 🏷️ Industry peers

`Κλάδος: <group> (<size>): P/E … · EV/EBIT … · FCF …`

- **Group:** the company's Yahoo industry if it has at least 8 companies; otherwise a hand-made group of related industries (`INDUSTRY_GROUPS` in `valuation/peers.py`); otherwise its sector (`τομέας …`).
- **Zones:** today's yield is ranked against the peers' yields (the company itself excluded). `φθηνή` (cheap) = cheaper than at least 2/3 of them, `ακριβή` (expensive) = dearer than at least 2/3, `στο μέσο` = in between. Ranking instead of averages means one P/E of 785 or a loss-maker distorts nothing.
- A metric is shown only if at least 7 peers have a value. A loss shows as `P/E ζημιές` (losses), not "expensive".
- Peers come from the weekly table, so their prices are up to a week old. A table older than 14 days is not shown.

### 📈 Growth and dividend

`Κέρδη +26% σε 1 χρόνο` = TTM EPS against a year ago · `×7.6 … (από χαμηλή βάση)` = multiplied, from a low base · `Ζημιές (EPS ≤ 0)` = losses · `μέρισμα` = dividend yield.

### 🩺 Health: Piotroski F-Score

This year against last year, nine pass/fail tests in three groups. `✓` passed,
`✗` failed, `–` not judged (data missing). Score 7–9 healthy, 4–6 average, 0–3 weak.

| Group (card) | Tests, in order |
|---|---|
| Κερδοφορία (profitability) | profitable · positive operating cash flow · ROA up · cash flow > net income |
| Χρέος/ρευστότητα (debt/liquidity) | less debt · current ratio up · no new shares |
| Αποδοτικότητα (efficiency) | gross margin up · asset turnover up |

Under the score: `🚩` = a serious failure whatever the score (losses, negative
operating cash flow, cash flow below 80% of earnings, new shares ≥ 2%);
`✗` = the other failed tests in words (`χρέος ↑` more debt, `ρευστότητα ↓`
lower liquidity, `νέες μετοχές` new shares, …).

### ⚠️ ℹ️ Notes

| Card | English |
|---|---|
| ⚠️ Αποτελέσματα σε N μέρες: ένα gap μπορεί να περάσει το stop | results in N days (≤ 14): a gap can jump the stop |
| ⚠️ Αποτελέσματα πριν N μέρες: η πτώση μπορεί να έχει θεμελιώδη αιτία | results N days ago (≤ 7): the drop may have a fundamental cause |
| ℹ️ Τα μετρητά πάνε σε επενδύσεις (capex ×2.1 σε 1 χρόνο) | FCF yield looks expensive because capex jumped |
| ℹ️ Χρηματοοικονομική εταιρεία … | bank/insurer: P/E only, see below |
| 📊 Θεμελιώδη: μη διαθέσιμα | no fundamentals (ETF, foreign filer, not in the database) |

The watchlist uses one line instead of the card: `📊 🟢 φθηνή · Υγεία 7/9 · ⚠️ αποτελέσματα σε 5 μέρες` (cheap · health 7/9 · results in 5 days).

### Banks and insurers

Deposits, loans and insurance float *are* their business, so EV/EBIT, FCF and
cash-flow tests mean nothing. For them the card shows **P/E only**, peers are
compared on P/E only, and the two cash-flow Piotroski tests are shown as `–`
and not counted (JPM: `✓✗✗✗ 2/7` becomes `✓–✗– 2/5`).

"Financial" comes from the Yahoo industry (`valuation/peers.is_financial`):
banks, capital markets, insurers, mortgage finance and lenders in Credit
Services; **not** exchanges and data providers (SPGI, CME), insurance brokers
(AON) or asset managers (BLK), whose cash flow is real. Hand-made exceptions:
V, MA, PYPL, WU are not financial; STT, NTRS, APO, AMP, PFG, RJF are.

---

## How the numbers are built

- **Point in time.** Every fundamental is joined to prices by its `filed_date`, never `period_end`: on 15 March the card only knows what had been filed by 15 March.
- **TTM** = sum of the last four quarters (or the fiscal year), from 10-Q/10-K. A TTM whose period ended more than 270 days ago is treated as "stopped filing" and dropped.
- **Shares:** diluted weighted average of the quarter; basic only where diluted is missing. Values filed in the wrong scale (thousands vs units) are repaired with net income ÷ EPS.
- **Debt** = borrowings, convertibles and notes. Operating leases are **excluded** on purpose.
- **Cash** = cash + marketable securities; restricted cash only where the company reports no plain cash line.
- **Companies without per-share earnings** (several share classes: V, BRK-B, HSY, KKR, ARES): earnings yield = net income TTM ÷ today's Yahoo market cap. Today only, so there is no 10-year history (`P/E ≈ … (χωρίς ιστορικό)`).
- **Filings missing from companyfacts** (since 07/2026 some, mostly utilities and REITs) are read from the filing's own XBRL by `trading-shared-data` ≥ 0.1.30; the database cannot tell the difference.

---

## Accuracy

Checked against Yahoo Finance on 25/11/2026 (`dev/yahoo_check_202611.py`, `dev/yahoo_compare_202611.py`): 52 stocks, of which 35 drawn at random by industry and 17 known-hard cases.

| Random sample, within 5% of Yahoo | Result |
|---|---|
| P/E | **27/28 = 96%** |
| EV without leases | **22/23 = 96%** |
| EV with leases (Yahoo adds leases to debt) | 20/23 = 87% |
| FCF | 17/25 = 68% (not used as a pass/fail criterion; the capex line differs from Yahoo's) |

Every P/E or EV difference above 15% has a written explanation (leases, a
near-zero base, Yahoo's adjusted `trailingEps`, share buybacks). The database is also
checked after each ingest with `quality_scores.diagnostics.integrity_report`:
no period stored twice, no balance copied into later quarters.

Industry coverage: the 🏷️ line appears for about 90% of the ~700 companies in the peer table.

## Known limits

- **Leases** are not debt here; Yahoo counts them. Retailers and airlines (TJX, HD, DAL) show lower debt than Yahoo.
- **Buybacks:** the share count is the quarter's average, so heavy buyers look ~4% bigger than today (FLR, TPR).
- **No 10-year history** for companies without per-share earnings (V, BRK-B, HSY, KKR, ARES): today's P/E only.
- **No EV/EBIT** for companies that don't report an operating-income line (oil majors, big pharma, REITs): the card shows P/E and FCF.
- **Industry** is Yahoo's *current* classification; fine for a card, a survivorship bias in a backtest.
- **SEC data gaps:** a few filings exist in neither companyfacts nor as an XBRL instance (BNL Q2 2026, APC 10-K 2025); a company that changes its fiscal year end (FERG) has no TTM until four new quarters exist.

---

## Setup

Python ≥ 3.11.

```bash
python -m venv venv
source venv/Scripts/activate        # Git Bash on Windows
pip install -e .                    # pulls trading-shared-data at the pinned tag
export DATABASE_URL="postgresql://…" # Neon connection string (not read from .env)
```

```python
from db import get_engine
from valuation.quick import quick_snapshot, format_card, format_line

eng = get_engine()
snap = quick_snapshot("HD", eng)
print("\n".join(format_card(snap)))     # the card
print("\n".join(format_line(snap)))     # the one-line watchlist version
```

`quick_snapshot` never raises: each part (P/E, EV, FCF, peers, health,
earnings date) fails on its own and is left out of the card.

Tests: `python -m pytest -q tests/` (no database or network needed).

## The weekly peer table

`.github/workflows/peer_table.yml`, Saturday 05:17 UTC, or by hand (Actions → peer table → Run workflow). Needs the repository secret `DATABASE_URL`.

`jobs/build_peer_table.py` computes today's three yields for every company and commits:

| File | Content |
|---|---|
| `peer_data/peer_yields.csv` | ticker, date, sector, industry, earnings/EBIT/FCF yield, financial flag, note |
| `peer_data/classification.json` | Yahoo sector/industry cache |
| `peer_data/excluded.csv` | dead tickers left out (delisted, renamed, recycled), checked against today's SEC list |

Safety: a new table replaces the old one only if at least 500 companies have a yield.

## Releasing

```bash
python -m pytest -q tests/
# bump version in pyproject.toml, then commit code only (never data/*.csv):
git add pyproject.toml valuation tests dev/*.py
git commit -m "… (vX.Y.Z)"
git pull --rebase --autostash        # the peer-table bot commits to main
git push && git tag vX.Y.Z && git push origin vX.Y.Z
# in the shared-data-layer folder: pin the new tag in the mail and the other repos
./update_pins.sh saa vX.Y.Z
```

Then run the peer table by hand and check the next mail.

## Repository layout

```
valuation/          pe, ev, yields, ttm (building blocks) · quick (the card) · snapshot (notebook analysis)
                    peers (groups, zones, is_financial) · peer_table · earnings_mcap · universe (dead tickers)
quality_scores/     piotroski (F-Score + red flags) · diagnostics (integrity_report)
jobs/               build_peer_table.py (weekly job)
peer_data/          the weekly table (written by the job)
dev/                one-off diagnostics and checks, named by month (read-only, kept as a record)
tests/              pytest, synthetic data
single_asset_analyzer.ipynb   full analysis of one stock
```

## License

See [LICENSE](LICENSE).
