import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

file_path = "/Users/patrickstar/Desktop/DT/Projects/FB/Data/FB2.xlsx"

# -------------------- Load & prep --------------------
df = pd.read_excel(file_path, parse_dates=True, index_col=0)
# remove covid window
df = df.loc[~((df.index >= "2020-02-20") & (df.index <= "2020-04-30"))]
df.columns = df.columns.str.strip()   # remove trailing spaces

# Daily returns
df["CAC_ret"] = df["CAC"].pct_change()

# One-week change in OAT-BUND spread (bps)
df["OATBUND_1w_chg"] = df["OATBUND"] - df["OATBUND"].shift(5)   # 5 trading days ~ 1 week

# Rolling vol (20d, 60d, 90d) on CAC returns
df["CAC_vol20"] = df["CAC_ret"].rolling(20).std(ddof=1)
df["CAC_vol60"] = df["CAC_ret"].rolling(60).std(ddof=1)
df["CAC_vol90"] = df["CAC_ret"].rolling(90).std(ddof=1)

# OAT-Bund daily change (bps)
df["OATBUND_chg"] = df["OATBUND"].diff()

# One-week RELATIVE change in OAT-BUND spread (percentage change), robust to near-zero denominators
base = df["OATBUND"].shift(5)
df["OATBUND_1w_chg_pct"] = np.where(np.abs(base) > 1e-9, (df["OATBUND"] / base) - 1.0, np.nan)

# --- NEW: rolling 60d std of the 1-week OAT-BUND change (for 1σ trigger) ---
df["OATBUND_1w_chg_vol60"] = df["OATBUND_1w_chg"].rolling(60).std(ddof=1)

# -------------------- Strategy params --------------------
# Price dip rule: r <= -idx_std_mult * CAC_vol60
idx_std_mult = 3.0    # set to 0.0 to disable the dip filter (your previous default)
holding = 60          # holding period in trading days
cooldown_days = 10    # cooldown between entries (trading days)

# Spread stress rule: OATBUND_1w_chg >= spread_std_mult * OATBUND_1w_chg_vol60
spread_std_mult = 3.0

trades = []
next_allowed_entry_idx = 0  # index in df.index; no entries before this index

# -------------------- Scan & build trades --------------------
for d in df.index[60:]:  # start after 60d so vol is valid
    cur_idx = df.index.get_loc(d)
    entry_idx = cur_idx + 5
    if entry_idx >= len(df):
        break  # no room to enter

    # cooldown
    if entry_idx < next_allowed_entry_idx:
        continue

    r = df.at[d, "CAC_ret"]
    vol = df.at[d, "CAC_vol60"]
    spread_chg_1w = df.at[d, "OATBUND_1w_chg"]
    spread_vol60 = df.at[d, "OATBUND_1w_chg_vol60"]

    # require valid numbers
    if pd.isna(r) or pd.isna(vol) or pd.isna(spread_chg_1w) or pd.isna(spread_vol60):
        continue

    # entry conditions: price dip + spread stress (both as z-like thresholds)
    dip_ok = (r <= -idx_std_mult * vol)
    spread_ok = (spread_chg_1w >= spread_std_mult * spread_vol60)

    if dip_ok and spread_ok:
        entry_day = df.index[entry_idx]
        entry_px = df.at[entry_day, "CAC"]

        exit_idx = min(entry_idx + holding, len(df) - 1)
        exit_day = df.index[exit_idx]
        exit_px = df.at[exit_day, "CAC"]

        ret = (exit_px / entry_px) - 1.0

        trades.append([
            d, entry_day, exit_day, ret, r, vol, spread_chg_1w
        ])

        # enforce cooldown from THIS entry
        next_allowed_entry_idx = entry_idx + cooldown_days

results = pd.DataFrame(
    trades,
    columns=["signal_day","entry","exit","return","event_ret","vol60","OATBUND_1w_chg"]
)

avg_trade_return = results["return"].mean() if not results.empty else np.nan
annualized = (1 + avg_trade_return) ** (252/holding) - 1 if pd.notna(avg_trade_return) else np.nan

# -------------------- Alpha vs CAC40 (benchmark) --------------------
assert "CAC" in df.columns, "CAC column missing in df"

def total_return(px_series, entry_day, exit_day):
    entry_px = px_series.loc[entry_day]
    exit_px  = px_series.loc[exit_day]
    return (exit_px / entry_px) - 1.0

idx_prices = df["CAC"]  # CAC40 as benchmark

index_rets, alpha_periods, alpha_anns = [], [], []

for _, row in results.iterrows():
    entry_day = row["entry"]
    exit_day  = row["exit"]
    strat_ret = row["return"]

    # CAC40 benchmark return for the same window
    idx_ret = total_return(idx_prices, entry_day, exit_day)
    index_rets.append(idx_ret)

    # Period excess (alpha over the holding window)
    gross_excess = (1.0 + strat_ret) / (1.0 + idx_ret)
    alpha_p = gross_excess - 1.0
    alpha_periods.append(alpha_p)

    # Annualised alpha (CAGR of excess)
    alpha_a = gross_excess ** (252 / holding) - 1.0
    alpha_anns.append(alpha_a)

results["index_ret"]    = index_rets
results["alpha_period"] = alpha_periods
results["alpha_ann"]    = alpha_anns

# -------------------- Summaries --------------------
n_trades = len(results)
avg_alpha_ann = results["alpha_ann"].mean() if n_trades else np.nan
gross_excess_total = (results["alpha_period"] + 1.0).prod() if n_trades else np.nan
alpha_ann_compounded = (
    gross_excess_total ** (252 / (n_trades * holding)) - 1.0
    if (n_trades > 0 and pd.notna(gross_excess_total))
    else np.nan
)

print("Number of trades:", n_trades)
print("Avg return per trade:", results["return"].mean() if n_trades else np.nan)
print("Win rate:", (results["return"] > 0).mean() if n_trades else np.nan)
print("Annualized Return:", annualized)
print("Total return (all trades):", results["return"].sum() if n_trades else np.nan)

if n_trades:
    print(results[["signal_day","entry","exit","return","index_ret","alpha_period","alpha_ann"]])
    print(f"\nAverage annualised alpha per trade: {avg_alpha_ann:.2%}")
    print(f"Compounded annualised alpha across all trades (rough): {alpha_ann_compounded:.2%}")
else:
    print("No trades generated.")

# -------------------- Plot rebased CAC paths --------------------
pre = 5               # days before entry to show
post = holding        # your holding period
x = np.arange(-pre, post + 1)
paths = []            # store each rebased path (with NaNs for missing pre-window)
cac_px = df["CAC"].astype(float)

if n_trades:
    plt.figure(figsize=(10,6))
    for _, row in results.iterrows():
        entry_day = row["entry"]
        exit_day  = row["exit"]

        # Positions (ints)
        entry_pos = df.index.get_loc(entry_day)
        exit_pos  = df.index.get_loc(exit_day)

        # Slice positions safely using iloc (positional)
        start_pos = max(0, entry_pos - pre)
        end_pos   = exit_pos  # inclusive

        seg = cac_px.iloc[start_pos:end_pos + 1]
        entry_px = cac_px.iloc[entry_pos]

        # Rebase to 1.0 at entry
        rebased_seg = seg / entry_px

        # Build fixed-length array for [-pre, ..., post]
        y = np.full(len(x), np.nan, dtype=float)

        # Where does this segment map into y?
        pre_avail = entry_pos - start_pos  # 0..pre
        y_start = pre - pre_avail          # index in y where seg starts
        y_end = y_start + len(rebased_seg) # exclusive

        # Clip in case exit < entry+post (shouldn’t with your logic, but safe)
        y_start_clip = max(0, y_start)
        y_end_clip = min(len(y), y_end)

        # Corresponding segment slice
        seg_start_clip = max(0, -y_start)  # if y_start < 0
        seg_end_clip = seg_start_clip + (y_end_clip - y_start_clip)

        y[y_start_clip:y_end_clip] = rebased_seg.values[seg_start_clip:seg_end_clip]

        paths.append(y)
        plt.plot(x, y, alpha=0.35)

    # Average path across trades (ignoring NaNs)
    if paths:
        mat = np.vstack(paths)
        avg_path = np.nanmean(mat, axis=0)
        plt.plot(x, avg_path, linewidth=2.0, label="Average path")

    # Decorations
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.axvline(0,   linestyle="--", linewidth=1, label="Entry (t=0)")
    plt.title("CAC40 Rebased Holding-Period Paths\n(t = -5 … holding; Entry rebased to 1.0)")
    plt.xlabel("Relative Days")
    plt.ylabel("Rebased Level (Entry = 1.0)")
    plt.legend()
    plt.tight_layout()

# -------------------- Return Distribution Histogram (1% bins) --------------------
rets = results["return"].dropna().values if n_trades else np.array([])
if rets.size == 0:
    print("No returns to plot.")
else:
    # 1% bin width
    bin_width = 0.01
    lo = np.floor(rets.min() / bin_width) * bin_width
    hi = np.ceil(rets.max() / bin_width) * bin_width
    bins = np.arange(lo, hi + bin_width, bin_width)

    # Fit normal: mean & std (guard sigma)
    mu = np.mean(rets)
    sigma = np.std(rets, ddof=1) if rets.size > 1 else 0.0

    plt.figure(figsize=(8,5))
    counts, bins, _ = plt.hist(rets, bins=bins, density=True, alpha=0.6, edgecolor="black")

    # Overlay normal PDF if sigma > 0
    if sigma > 0:
        x_plot = np.linspace(lo, hi, 1000)
        pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(- (x_plot - mu)**2 / (2 * sigma**2))
        plt.plot(x_plot, pdf, "-", lw=2, label=f"N({mu:.3f}, {sigma:.3f}²)")

    plt.title("Distribution of Holding-Period Returns (Bin width = 1%)")
    plt.xlabel("Return per Trade")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"Mean: {mu:.4f}, Std: {sigma:.4f}")

# -------------------- Save results --------------------
OUT_DIR = Path("/Users/patrickstar/Desktop/DT/Projects/FB/Output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")

# Make a copy with tidy date strings (nice for Excel)
results_out = results.copy()
for c in ["signal_day","entry","exit"]:
    results_out[c] = pd.to_datetime(results_out[c]).dt.strftime("%Y-%m-%d")

# CSV (set precision)
csv_path = OUT_DIR / f"FB_results_{ts}.csv"
results_out.to_csv(csv_path, index=False, float_format="%.6f")

# Excel (requires openpyxl or xlsxwriter installed)
xlsx_path = OUT_DIR / f"FB_results_{ts}.xlsx"
results_out.to_excel(xlsx_path, index=False)
print("Saved:", csv_path, "\nSaved:", xlsx_path)
