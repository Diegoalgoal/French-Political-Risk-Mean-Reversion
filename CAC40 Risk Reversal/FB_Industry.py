# --- FB.Multi by Industry (simple 30-day holds; sequential; late-IPO safe) ---
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from math import sqrt

# ========== Paths ==========
FILE_PATH = "/Users/patrickstar/Desktop/DT/Projects/FB/Data/FE_Cleaned.xlsx"
TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path("/Users/patrickstar/Desktop/DT/Projects/FB/Output")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def savefig(fig, name: str):
    p = FIG_DIR / f"{name}_{TS}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {p}")
    try: print(f"[link ] {p.resolve().as_uri()}")
    except Exception: pass
    return p

def savefile(path: Path, label="Saved"):
    print(f"{label}: {path}")
    try: print("Link :", path.resolve().as_uri())
    except Exception: pass

def cum_from_first_valid(ret_s: pd.Series) -> pd.Series:
    """Cumprod from first non-NaN; NaN before."""
    out = pd.Series(np.nan, index=ret_s.index, dtype="float64")
    start = ret_s.first_valid_index()
    if start is None: return out
    out.loc[start:] = (1.0 + ret_s.loc[start:].fillna(0.0)).cumprod()
    return out

# ========== Universe ==========
UNIVERSE = [
    "OR","DG","STLAP","TTE","DSY","AI","ERF","CS","BNP","BN","CAP","CA","SGO","EL","MC","EDEN","ML",
    "KER","PUB","RNO","SAF","HO","TEP","RMS","ENGI","ORA","MT NA Equity","EN","ALO","VIE","SAN","GLE",
    "SU","AIR","URW","LR","ACA","RI","STMPA","WLN","VIV","ATO","SW","TE8=A","SOLB BB Equity","LHM MC Equity",
    "EDF","GTO NA Equity","SEV","TFI"
]

# ========== Industry map ==========
INDUSTRY_MAP = {
    "OR":"Consumer Staples", "BN":"Consumer Staples", "CA":"Consumer Staples",
    "RI":"Consumer Staples", "SW":"Consumer Discretionary",
    "MC":"Luxury", "KER":"Luxury", "RMS":"Luxury",
    "EL":"Consumer Discretionary",
    "PUB":"Communication Services", "VIV":"Communication Services", "TFI":"Communication Services",
    "ORA":"Communication Services",
    "DG":"Industrials", "EN":"Industrials", "ALO":"Industrials", "SU":"Industrials",
    "LR":"Industrials", "ATO":"Industrials", "TEP":"Industrials",
    "AIR":"Aerospace & Defense", "SAF":"Aerospace & Defense", "HO":"Aerospace & Defense",
    "SGO":"Materials", "SOLB BB Equity":"Materials", "MT NA Equity":"Materials",
    "TTE":"Energy", "ENGI":"Utilities", "VIE":"Utilities", "EDF":"Utilities", "SEV":"Utilities",
    "SAN":"Health Care", "ERF":"Health Care",
    "CS":"Financials", "BNP":"Financials", "GLE":"Financials", "ACA":"Financials",
    "DSY":"Technology", "STMPA":"Technology", "WLN":"Technology", "GTO NA Equity":"Technology",
    "RNO":"Automobiles & Components", "ML":"Automobiles & Components", "STLAP":"Automobiles & Components",
    "URW":"Real Estate",
    "EDEN":"Financials", "TE8=A":"Energy", "LHM MC Equity":"Luxury",
}

# ========== Load & prep ==========
df = pd.read_excel(FILE_PATH, parse_dates=True, index_col=0)
# (optional) remove COVID whipsaw
df = df.loc[~((df.index >= "2020-02-20") & (df.index <= "2020-04-30"))]
df.columns = df.columns.str.strip()
df = df[~df.index.duplicated(keep="first")].copy().sort_index()

# Benchmarks
assert {"STOXX","CAC","OATBUND"}.issubset(df.columns), "Missing core columns: need STOXX, CAC, OATBUND"
df["CAC_ret"]   = df["CAC"].astype(float).pct_change(fill_method=None)
df["STOXX_ret"] = df["STOXX"].astype(float).pct_change(fill_method=None)

# Spread transforms for the trigger
df["OATBUND_1w_chg"]       = df["OATBUND"].astype(float) - df["OATBUND"].astype(float).shift(5)
df["OATBUND_1w_chg_vol60"] = df["OATBUND_1w_chg"].rolling(60).std(ddof=1)

# ========== Parameters (same entry rules; simple 30-day hold) ==========
BASE_PARAMS = dict(
    holding=30,            # fixed 30 trading days
    cooldown_days=5,       # wait after exit before next entry
    spread_std_mult=2.0,   # OAT-Bund 1w shock threshold in stdevs
    idx_std_mult=1.5,      # dip threshold vs stock VOL60
    entry_window_fwd=30    # must find dip within 30d of the macro shock
)

TRAIN_END = pd.Timestamp("2010-01-01")
OOS_REBASE_DATE = TRAIN_END + pd.Timedelta(days=1)

# ========== Core per-name simulator (sequential, no stop) ==========
def simulate_name_simple(df_in: pd.DataFrame, params: dict) -> pd.Series:
    """
    Build daily return series:
      - 0% when flat, stock daily returns when in a 30-day long trade
      - Trades triggered by OATBUND shock + first dip within window
      - Sequential: no overlapping trades; search resumes after exit + cooldown
    """
    holding = params["holding"]; cooldown = params["cooldown_days"]
    spread_k = params["spread_std_mult"]; dip_k = params["idx_std_mult"]; win_fwd = params["entry_window_fwd"]

    s = pd.Series(0.0, index=df_in.index, dtype="float64")  # 0% when out
    ret = df_in["RET"].astype(float)
    vol = df_in["VOL60"].astype(float)
    ob_chg = df_in["OATBUND_1w_chg"].astype(float)
    ob_vol = df_in["OATBUND_1w_chg_vol60"].astype(float)

    i = 60  # enough history for 60d rolling measures
    N = len(df_in)

    while i < N:
        # Macro shock trigger
        if pd.notna(ob_chg.iat[i]) and pd.notna(ob_vol.iat[i]) and (ob_chg.iat[i] >= spread_k * ob_vol.iat[i]):
            # Look forward win_fwd days for the first dip
            s_idx = i
            e_idx = min(i + win_fwd, N - 1)
            sub_ret = ret.iloc[s_idx:e_idx+1]
            sub_vol = vol.iloc[s_idx:e_idx+1]
            dip_mask = (sub_ret <= (-dip_k * sub_vol))
            where = np.flatnonzero(dip_mask.values)

            if where.size > 0:
                entry_idx = s_idx + int(where[0])
                exit_idx  = min(entry_idx + holding, N - 1)

                # Apply stock daily returns during the position (next day to exit inclusive)
                if exit_idx > entry_idx:
                    s.iloc[entry_idx+1:exit_idx+1] = ret.iloc[entry_idx+1:exit_idx+1].values

                # Jump to after cooldown
                i = exit_idx + cooldown
                continue  # resume scanning from there

        i += 1  # no trigger: move forward by one day

    return s  # daily returns (0 when flat)

# ========== Build per-name series (allow all; late-IPO handled) ==========
WARMUP_DAYS = 60  # mute early period while VOL60 is forming

per_name_daily = {}
per_name_eq    = {}
ELIGIBLE       = []

present = [n for n in UNIVERSE if n in df.columns]
print(f"[INFO] Names present in sheet: {len(present)} / {len(UNIVERSE)}")

for name in present:
    s_px = df[name].astype(float)
    first_valid = s_px.dropna().index.min()
    if pd.isna(first_valid):
        print(f"[SKIP] {name}: no data")
        continue

    dfx = df.copy()
    dfx["PX"]    = s_px
    dfx["RET"]   = dfx["PX"].pct_change(fill_method=None)
    dfx["VOL60"] = dfx["RET"].rolling(60).std(ddof=1)

    # Simulate sequential 30d trades
    daily = simulate_name_simple(dfx, BASE_PARAMS)

    # Late-IPO handling: NaN prior to listing; NaN during warm-up after IPO
    daily = daily.copy()
    daily.loc[daily.index < first_valid] = np.nan
    try:
        start_pos   = dfx.index.get_loc(first_valid)
        warm_cutoff = dfx.index[min(start_pos + WARMUP_DAYS, len(dfx.index)-1)]
        daily.loc[(daily.index >= first_valid) & (daily.index < warm_cutoff)] = np.nan
    except KeyError:
        pass

    per_name_daily[name] = daily
    per_name_eq[name]    = cum_from_first_valid(daily)
    ELIGIBLE.append(name)

print(f"[INFO] Eligible names kept: {len(ELIGIBLE)}")

# ========== Industry aggregation (mean of daily returns; skip missing) ==========
industry_members = {}
for name in ELIGIBLE:
    industry = INDUSTRY_MAP.get(name, "Other")
    industry_members.setdefault(industry, []).append(name)

per_industry_daily = {}
per_industry_eq    = {}
all_index = df.index

for ind, names in industry_members.items():
    if not names: 
        continue
    aligned = pd.DataFrame({n: per_name_daily[n].reindex(all_index) for n in names})
    ind_daily = aligned.mean(axis=1, skipna=True)  # average where data exists
    per_industry_daily[ind] = ind_daily
    per_industry_eq[ind]    = cum_from_first_valid(ind_daily)

# ========== OOS rebase (>= 2010-01-02) ==========
OOS_IDX = df.index[df.index >= OOS_REBASE_DATE]
def rebase_to_one_if_possible(eq_series: pd.Series, idx_target: pd.DatetimeIndex) -> pd.Series:
    s = eq_series.reindex(idx_target)
    first = s.first_valid_index()
    if first is None:
        return s
    base = float(s.loc[first])
    if not np.isfinite(base) or base == 0:
        return s
    s = s / base
    s.loc[:first] = np.nan
    return s

per_industry_eq_oos = {ind: rebase_to_one_if_possible(eq, OOS_IDX) for ind, eq in per_industry_eq.items()}

# ========== GRAPH A: Full-sample ==========
if any(s.notna().any() for s in per_industry_eq.values()):
    fig = plt.figure(figsize=(12,7))
    for ind, s in sorted(per_industry_eq.items()):
        if s.notna().any():
            plt.plot(s.index, s.values, linewidth=2.0, label=f"{ind} ({len(industry_members[ind])})")
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.title("Industry Strategy — Simple 30d Holds (no overlap)\nEqual-weight of member daily returns")
    plt.xlabel("Date"); plt.ylabel("Cumulative Growth")
    plt.legend(ncol=2, fontsize=9, frameon=False)
    plt.tight_layout()
    savefig(fig, "industry_equity_fullsample_simple30")
else:
    print("[WARN] No non-NaN industry series for full sample; skipping plot A")

# ========== GRAPH B: OOS ==========
if any(s.notna().any() for s in per_industry_eq_oos.values()):
    fig = plt.figure(figsize=(12,7))
    for ind, s in sorted(per_industry_eq_oos.items()):
        if s.notna().any():
            plt.plot(s.index, s.values, linewidth=2.0, label=f"{ind} ({len(industry_members[ind])})")
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.title(f"Industry Strategy — Simple 30d Holds (OOS ≥ {OOS_REBASE_DATE.date()})")
    plt.xlabel("Date"); plt.ylabel("Cumulative Growth (rebased in OOS)")
    plt.legend(ncol=2, fontsize=9, frameon=False)
    plt.tight_layout()
    savefig(fig, "industry_equity_oos_simple30")
else:
    print("[WARN] No non-NaN industry series in OOS; skipping plot B")

# ========== Results table ==========
rows = []
for ind, s_eq in per_industry_eq.items():
    final_mult = float(s_eq.dropna().iloc[-1]) if s_eq.notna().any() else np.nan
    n_days = int(s_eq.dropna().shape[0])
    cagr = (final_mult ** (252 / n_days) - 1) if (n_days > 0 and final_mult > 0) else np.nan
    rows.append({
        "industry": ind,
        "n_members": len(industry_members.get(ind, [])),
        "final_mult": final_mult,
        "annualized_return": cagr,
        "members": ", ".join(sorted(industry_members.get(ind, []))),
    })

industry_table = pd.DataFrame(rows).sort_values(
    ["annualized_return","final_mult"], ascending=[False, False]
) if rows else pd.DataFrame(columns=["industry","n_members","final_mult","annualized_return","members"])

print("\n=== Industry Strategy Results (simple 30d holds; equal-weight) ===")
if industry_table.empty:
    print("(no data)")
else:
    def _fmt_final(v): return f"{v:,.2f}" if pd.notna(v) else ""
    def _fmt_cagr(v):  return f"{v:,.2%}" if pd.notna(v) else ""
    print(industry_table[["industry","n_members","final_mult","annualized_return","members"]].to_string(
        index=False,
        formatters={"final_mult": _fmt_final, "annualized_return": _fmt_cagr}
    ))

csv_industry = OUT_DIR / f"industry_results_{TS}.csv"
industry_table.to_csv(csv_industry, index=False)
savefile(csv_industry, "Industry results CSV")
