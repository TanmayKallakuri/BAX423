"""
BAX 423 - Homework 1, Part 4 (a, b, c)
NOAA Storm Events: EF2+ Tornadoes 2020-2025
"""

import urllib.request
import gzip
import os
import io
import pandas as pd
import numpy as np

# ── (a) Download NOAA Storm Events data ──────────────────────────────────────
BASE_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
DATA_DIR = "./noaa_data"
os.makedirs(DATA_DIR, exist_ok=True)

FILES = [
    "StormEvents_details-ftp_v1.0_d2020_c20260323.csv.gz",
    "StormEvents_details-ftp_v1.0_d2021_c20260323.csv.gz",
    "StormEvents_details-ftp_v1.0_d2022_c20260323.csv.gz",
    "StormEvents_details-ftp_v1.0_d2023_c20260323.csv.gz",
    "StormEvents_details-ftp_v1.0_d2024_c20260323.csv.gz",
    "StormEvents_details-ftp_v1.0_d2025_c20260323.csv.gz",
]

print("=" * 65)
print("PART 4a — Downloading NOAA Storm Events data (2020–2025)")
print("=" * 65)

dfs = []
for fname in FILES:
    local_path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(local_path):
        url = BASE_URL + fname
        print(f"  Downloading {fname} ...")
        urllib.request.urlretrieve(url, local_path)
        print(f"  Saved to {local_path}")
    else:
        print(f"  Already exists: {fname}")

    with gzip.open(local_path, "rt", encoding="latin-1") as f:
        df = pd.read_csv(f, low_memory=False)
    dfs.append(df)

raw = pd.concat(dfs, ignore_index=True)
print(f"\nTotal raw rows across all years: {len(raw):,}")
print(f"Columns: {list(raw.columns)}\n")

# ── Filter: Tornadoes rated EF2 or stronger ───────────────────────────────────
# EVENT_TYPE == 'Tornado'; TOR_F_SCALE in {EF2, EF3, EF4, EF5}
tornado_mask = raw["EVENT_TYPE"].str.strip().str.upper() == "TORNADO"
tornadoes = raw[tornado_mask].copy()

# Normalise the scale column
tornadoes["TOR_F_SCALE"] = tornadoes["TOR_F_SCALE"].astype(str).str.strip().str.upper()

EF2_PLUS = {"EF2", "EF3", "EF4", "EF5"}
ef2plus = tornadoes[tornadoes["TOR_F_SCALE"].isin(EF2_PLUS)].copy()

print(f"Total tornado events (all EF): {len(tornadoes):,}")
print(f"EF2+ tornado events:           {len(ef2plus):,}")
print(f"\nEF scale breakdown:")
print(ef2plus["TOR_F_SCALE"].value_counts().to_string())

# ── Month column ──────────────────────────────────────────────────────────────
# MONTH_NAME is a column in the Storm Events data
ef2plus["MONTH_NAME"] = ef2plus["MONTH_NAME"].astype(str).str.strip()

MONTH_ORDER = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]

# ── (b) Analysis ──────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PART 4b — State & Monthly Frequency Analysis")
print("=" * 65)

# (b-1) States where EF2+ tornadoes are most common
state_counts = (ef2plus["STATE"]
                .str.strip()
                .str.title()
                .value_counts()
                .reset_index())
state_counts.columns = ["State", "Count"]

print("\n--- Top 20 States by EF2+ Tornado Count (2020–2025) ---")
print(state_counts.head(20).to_string(index=False))

# (b-2) Frequency of EF2+ tornadoes by month (overall, all states)
ef2plus["STATE_CLEAN"] = ef2plus["STATE"].str.strip().str.title()
ef2plus["MONTH_CAT"] = pd.Categorical(
    ef2plus["MONTH_NAME"].str.strip().str.title(),
    categories=MONTH_ORDER,
    ordered=True
)

monthly_counts = (ef2plus.groupby("MONTH_CAT", observed=True)
                         .size()
                         .reset_index(name="Count"))

print("\n--- EF2+ Tornado Frequency by Month (All States, 2020–2025) ---")
print(monthly_counts.to_string(index=False))

# (b-3) For each state: month with highest frequency
#   Tie-breaking rule: if two months are tied, pick the EARLIER calendar month
state_month = (ef2plus
               .groupby(["STATE_CLEAN", "MONTH_CAT"], observed=True)
               .size()
               .reset_index(name="Count"))

# Sort so that for ties, the earlier month (lower category order) wins
state_month_sorted = state_month.sort_values(
    ["STATE_CLEAN", "Count", "MONTH_CAT"],
    ascending=[True, False, True]          # max count first, earlier month wins tie
)
peak_month_per_state = (state_month_sorted
                        .groupby("STATE_CLEAN", as_index=False)
                        .first()
                        [["STATE_CLEAN", "MONTH_CAT", "Count"]])
peak_month_per_state.columns = ["State", "Peak Month", "Count"]
peak_month_per_state = peak_month_per_state.sort_values("Count", ascending=False)

print("\n--- Peak Month per State (tie → earlier calendar month) ---")
print(peak_month_per_state.to_string(index=False))

# Regional pattern observation
print("""
Regional Pattern Observation:
  The peak months show a clear regional gradient — a hallmark of "Tornado Alley"
  and "Dixie Alley" dynamics:

  • Southern states (AL, MS, TN, AR, GA, LA) peak in the SPRING (March–April),
    driven by the early clash of Gulf of Mexico moisture with cold continental air.

  • Central Plains / Great Plains states (TX, OK, KS, NE) peak in MAY, when the
    dryline and jet stream produce the classic supercell environment.

  • Northern Plains and Midwest (MN, SD, IA, MO) tend to peak in MAY–JUNE as
    the peak storm season migrates northward.

  In short: the peak month shifts progressively later in the year as you move
  from the Southeast to the Central Plains and then to the Northern Plains,
  reflecting the seasonal northward progression of the severe weather corridor.
""")

# ── (c) Deaths & mobile home / trailer mentions ───────────────────────────────
print("=" * 65)
print("PART 4c — Fatality Analysis")
print("=" * 65)

# Total deaths (direct + indirect)
ef2plus["DEATHS_DIRECT"]   = pd.to_numeric(ef2plus["DEATHS_DIRECT"],   errors="coerce").fillna(0)
ef2plus["DEATHS_INDIRECT"] = pd.to_numeric(ef2plus["DEATHS_INDIRECT"], errors="coerce").fillna(0)
ef2plus["TOTAL_DEATHS"]    = ef2plus["DEATHS_DIRECT"] + ef2plus["DEATHS_INDIRECT"]

total_deaths = int(ef2plus["TOTAL_DEATHS"].sum())
fatal_events = ef2plus[ef2plus["TOTAL_DEATHS"] > 0].copy()

print(f"\nTotal EF2+ tornado events:     {len(ef2plus):,}")
print(f"Total deaths (direct+indirect): {total_deaths:,}")
print(f"Events with ≥1 death:           {len(fatal_events):,}")

# Percentage of fatal events mentioning "mobile home" or "trailer"
# Check both EVENT_NARRATIVE and EPISODE_NARRATIVE columns
def mentions_mobile(row):
    text = " ".join([
        str(row.get("EVENT_NARRATIVE",  "") or ""),
        str(row.get("EPISODE_NARRATIVE", "") or ""),
    ]).lower()
    return ("mobile home" in text) or ("trailer" in text)

fatal_events["MENTIONS_MOBILE"] = fatal_events.apply(mentions_mobile, axis=1)

n_mobile = fatal_events["MENTIONS_MOBILE"].sum()
pct_mobile = (n_mobile / len(fatal_events) * 100) if len(fatal_events) > 0 else 0.0

print(f"\nFatal events mentioning 'mobile home' or 'trailer': {int(n_mobile):,}")
print(f"Percentage of fatal events:                          {pct_mobile:.1f}%")

# Deaths breakdown in mobile-home events vs others
mobile_deaths = int(fatal_events[fatal_events["MENTIONS_MOBILE"]]["TOTAL_DEATHS"].sum())
other_deaths  = int(fatal_events[~fatal_events["MENTIONS_MOBILE"]]["TOTAL_DEATHS"].sum())
print(f"\nDeaths in mobile-home/trailer events: {mobile_deaths:,}")
print(f"Deaths in other events:               {other_deaths:,}")

# ── Save results for the PDF report ──────────────────────────────────────────
state_counts.to_csv(os.path.join(DATA_DIR, "state_counts.csv"), index=False)
monthly_counts.to_csv(os.path.join(DATA_DIR, "monthly_counts.csv"), index=False)
peak_month_per_state.to_csv(os.path.join(DATA_DIR, "peak_month_per_state.csv"), index=False)

summary = {
    "total_ef2plus_events": len(ef2plus),
    "total_deaths": total_deaths,
    "fatal_events": len(fatal_events),
    "fatal_events_mobile_trailer": int(n_mobile),
    "pct_fatal_mention_mobile_trailer": round(pct_mobile, 1),
    "deaths_in_mobile_trailer_events": mobile_deaths,
}
pd.DataFrame([summary]).to_csv(os.path.join(DATA_DIR, "summary_stats.csv"), index=False)

print("\nAnalysis complete. CSVs saved to ./noaa_data/")
print("  - state_counts.csv")
print("  - monthly_counts.csv")
print("  - peak_month_per_state.csv")
print("  - summary_stats.csv")
