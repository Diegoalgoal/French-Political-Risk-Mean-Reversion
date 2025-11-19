# --- FB.Final (OR strategy; non-levered with costs; no leverage paths) ---
import matplotlib
matplotlib.use("Agg")  # headless

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from itertools import product
from math import sqrt, pi

# ========== Paths & helpers ==========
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
    try:
        print(f"[link ] {p.resolve().as_uri()}")
    except Exception:
        pass
    return p

def savefile(path: Path, label="Saved"):
    print(f"{label}: {path}")
    try:
        print("Link :", path.resolve().as_uri())
    except Exception:
        pass

# ========== Load & prep ==========
# Expecting columns: Dates, CAC, OATBUND, STOXX, OR
df = pd.read_excel(FILE_PATH, parse_dates=True, index_col=0)
# remove covid window (kept from your version)
df = df.loc[~((df.index >= "2020-02-20") & (df.index <= "2020-04-30"))]
df.columns = df.columns.str.strip()

# ensure unique, ordered DatetimeIndex (prevents .loc ambiguity)
df = df[~df.index.duplicated(keep="first")].copy()
df = df.sort_index()

# --------- Traded single-name ----------
ASSET_COL = "OR"        # L'Oréal (Euronext: OR)
# ---------------------------------------

assert {"STOXX","CAC","OATBUND", ASSET_COL}.issubset(df.columns), "Missing core columns."

# Benchmarks (for reference)
df["CAC_ret"]   = df["CAC"].astype(float).pct_change(fill_method=None)
df["STOXX_ret"] = df["STOXX"].astype(float).pct_change(fill_method=None)

# Spread transforms (unchanged)
df["OATBUND_1w_chg"]       = df["OATBUND"].astype(float) - df["OATBUND"].astype(float).shift(5)
base = df["OATBUND"].shift(5)
df["OATBUND_1w_chg_pct"]   = np.where(np.abs(base) > 1e-9, (df["OATBUND"]/base) - 1.0, np.nan)
df["OATBUND_1w_chg_vol60"] = df["OATBUND_1w_chg"].rolling(60).std(ddof=1)

# --- Map traded asset to PX/RET/VOL60 ---
df["PX"]    = df[ASSET_COL].astype(float)
df["RET"]   = df["PX"].pct_change(fill_method=None)
df["VOL60"] = df["RET"].rolling(60).std(ddof=1)

# ========== Parameters ==========
BASE_PARAMS = dict(
    holding=30,              # trading days
    cooldown_days=5,
    spread_std_mult=2,
    idx_std_mult=1.5,        # dip threshold vs VOL60 for OR
    entry_window_fwd=30,     # on/after signal (0..window)
    stop_loss_pct=0.05
)

# ---- Cost schema (used to price trades; non-levered portfolio uses net % vs notional) ----
# We still define IG-style knobs for spread; carry is 0 for non-levered cash equity.
COSTS = dict(
    stake_gbp_per_pt = 1.0,          # £ per 1.00 price unit of OR (if data are EUR, this is £/€)
    margin_per_1gbppt = 390.0,       # used only to scale spread if you stick with rate inputs
    carry_rate_per_day = 0.0,        # non-levered: no carry
    spread_rate_per_side = 0.0020,   # 0.20% of "margin" per side (open & close)
    # Optional: you can override with fixed £/trade instead of a rate:
    # spread_open_gbp_per_1gbppt = 0.5,
    # spread_close_gbp_per_1gbppt = 0.5,
    # daily_carry_per_1gbppt = 0.0
)

# Macro event filters (kept; currently unused)
EVENT_DATES = []
EVENT_BLACKOUT_PRE  = 1
EVENT_BLACKOUT_POST = 1

# Train/Test split + grid toggle
TRAIN_END = pd.Timestamp("2010-01-01")
RUN_GRID = True

# ========== Helpers ==========
def blackout_mask(index: pd.DatetimeIndex,
                  event_dates: list[pd.Timestamp],
                  pre_days: int, post_days: int) -> pd.Series:
    if not event_dates:
        return pd.Series(False, index=index)
    mask = pd.Series(False, index=index)
    for d in event_dates:
        mask |= (index >= (d - pd.Timedelta(days=pre_days))) & (index <= (d + pd.Timedelta(days=post_days)))
    return mask

# ========== Strategy engine (trades OR) ==========
def run_strategy(df_in: pd.DataFrame, params: dict,
                 event_dates: list[pd.Timestamp] = None,
                 pre_days: int = 0, post_days: int = 0):
    """
    Trades OR (PX/RET/VOL60):
      - Signal: OATBUND 1w change >= spread_std_mult * its 60d stdev
      - Entry: first day within entry_window_fwd where RET <= -idx_std_mult * VOL60
      - Exit: stop-loss or max holding
    Returns:
      results (per-trade; raw returns),
      portfolio_daily_ret (raw strategy daily),
      sharpe,
      extras
    """
    holding          = params["holding"]
    cooldown_days    = params["cooldown_days"]
    spread_std_mult  = params["spread_std_mult"]
    idx_std_mult     = params["idx_std_mult"]
    entry_window_fwd = params["entry_window_fwd"]
    stop_loss_pct    = params["stop_loss_pct"]

    df_loc = df_in.copy()

    # helpers
    def window_bounds(start_idx: int, window_fwd: int):
        start = start_idx
        end = min(start_idx + window_fwd, len(df_loc) - 1)
        return start, end

    def first_dip_entry_idx_after_signal(start_idx: int, window_fwd: int):
        s, e = window_bounds(start_idx, window_fwd)
        sub = df_loc.iloc[s:e+1]
        cond = sub["RET"] <= (-idx_std_mult * sub["VOL60"])
        where = np.flatnonzero(cond.values)
        if where.size == 0:
            return None
        return s + int(where[0])

    def apply_stop_loss(entry_idx: int, max_holding: int, entry_px: float):
        last_idx = min(entry_idx + max_holding, len(df_loc) - 1)
        for t in range(entry_idx + 1, last_idx + 1):
            px_close = float(df_loc["PX"].iloc[t])
            ret = px_close / entry_px - 1.0
            if ret <= -stop_loss_pct:
                return t, entry_px * (1 - stop_loss_pct), True, (t - entry_idx)
        px = float(df_loc["PX"].iloc[last_idx])
        return last_idx, px, False, (last_idx - entry_idx)

    blk = blackout_mask(df_loc.index, event_dates or [], pre_days, post_days)

    trades = []
    next_allowed_entry_idx = 0

    # Positional loop to avoid label ambiguity
    for i in range(60, len(df_loc)):
        if bool(blk.iat[i]):
            continue

        d = df_loc.index[i]
        cur_idx = i

        spread_chg_1w = df_loc["OATBUND_1w_chg"].iat[i]
        spread_vol60  = df_loc["OATBUND_1w_chg_vol60"].iat[i]
        if pd.isna(spread_chg_1w) or pd.isna(spread_vol60):
            continue
        if spread_chg_1w < spread_std_mult * spread_vol60:
            continue

        entry_idx = first_dip_entry_idx_after_signal(cur_idx, entry_window_fwd)
        if entry_idx is None or entry_idx < next_allowed_entry_idx:
            continue

        entry_day = df_loc.index[entry_idx]
        entry_px  = float(df_loc.at[entry_day, "PX"])

        exit_idx, exit_px, stop_hit, days_held = apply_stop_loss(entry_idx, holding, entry_px)
        exit_day = df_loc.index[exit_idx]
        strat_ret = exit_px / entry_px - 1.0

        trades.append([
            d, entry_day, exit_day, strat_ret,
            float(df_loc["RET"].iat[i]), float(df_loc["VOL60"].iat[i]),
            float(spread_chg_1w), bool(stop_hit), int(days_held)
        ])

        next_allowed_entry_idx = entry_idx + cooldown_days

    results = pd.DataFrame(trades, columns=[
        "signal_day","entry","exit","return","event_ret","vol60","OATBUND_1w_chg","stop_hit","days_held"
    ])

    # build *raw* portfolio daily returns (equal-weight across overlapping trades)
    def trade_daily_series(entry_day, exit_day, realized_total_ret):
        s = pd.Series(index=df_loc.index, dtype="float64")
        entry_pos = df_loc.index.get_loc(entry_day)
        exit_pos  = df_loc.index.get_loc(exit_day)
        if exit_pos <= entry_pos:
            return s
        ret_win = df_loc["RET"].iloc[entry_pos+1:exit_pos+1].astype(float).copy()
        if ret_win.empty:
            return s
        gross_raw = (1.0 + ret_win).prod()
        desired   = 1.0 + float(realized_total_ret)
        if gross_raw != 0.0:
            last = ret_win.index[-1]
            ret_win.loc[last] = (1.0 + ret_win.loc[last]) * (desired / gross_raw) - 1.0
        s.loc[ret_win.index] = ret_win.values
        return s

    if results.empty:
        portfolio_daily_ret = pd.Series(0.0, index=df_loc.index, dtype="float64")
        sharpe = np.nan
    else:
        contrib = pd.concat(
            [trade_daily_series(r["entry"], r["exit"], r["return"]) for _, r in results.iterrows()],
            axis=1
        )
        portfolio_daily_ret = contrib.mean(axis=1, skipna=True).fillna(0.0).astype("float64")
        sd = float(portfolio_daily_ret.std(ddof=1))
        sharpe = (float(portfolio_daily_ret.mean()) / sd * sqrt(252)) if sd > 0 else np.nan

    extras = dict(portfolio_daily_ret=portfolio_daily_ret)
    return results, portfolio_daily_ret, sharpe, extras

# ========== OLS alpha (kept) ==========
def ols_alpha_beta(y: pd.Series, x: pd.Series, ann=True):
    data = pd.DataFrame({"y": y, "x": x}).dropna()
    if data.empty:
        return np.nan, np.nan, np.nan
    X = np.column_stack([np.ones(len(data)), data["x"].values])
    b, *_ = np.linalg.lstsq(X, data["y"].values, rcond=None)
    y_hat = X @ b
    ss_res = ((data["y"].values - y_hat)**2).sum()
    ss_tot = ((data["y"].values - data["y"].mean())**2).sum()
    R2 = 1 - ss_res/ss_tot if ss_tot != 0 else np.nan
    alpha_daily, beta = b[0], b[1]
    alpha = (1+alpha_daily)**252 - 1 if ann else alpha_daily
    return float(alpha), float(beta), float(R2)

# ========== Trade costs (non-levered) ==========
def attach_costs_rates(results: pd.DataFrame, px: pd.Series, costs: dict) -> pd.DataFrame:
    """
    Compute per-trade cash P&L with spread costs (no carry for non-levered),
    then convert to net % vs notional (s * entry_px). This is what we use
    to form a non-levered, costed portfolio return series.
    """
    if results.empty:
        return results

    s = float(costs.get("stake_gbp_per_pt", 1.0))
    k_margin = float(costs["margin_per_1gbppt"])

    # Spread: prefer fixed open/close; else rate per side * margin
    if "spread_open_gbp_per_1gbppt" in costs and "spread_close_gbp_per_1gbppt" in costs:
        spr_open = float(costs["spread_open_gbp_per_1gbppt"])
        spr_close= float(costs["spread_close_gbp_per_1gbppt"])
    else:
        spr_side = float(costs.get("spread_rate_per_side", 0.0020)) * k_margin
        spr_open = spr_side
        spr_close= spr_side

    out = results.copy()
    out["entry"] = pd.to_datetime(out["entry"])
    out["exit"]  = pd.to_datetime(out["exit"])
    out["entry_px"] = out["entry"].map(px.astype(float))
    out["exit_px"]  = out["exit"].map(px.astype(float))

    # Price move & cash P&L
    out["points_move"]   = out["exit_px"] - out["entry_px"]
    out["gross_pnl_gbp"] = s * out["points_move"]

    # Costs (no carry in non-levered)
    out["spread_cost_gbp"] = (spr_open + spr_close) * (s / 1.0)
    out["carry_cost_gbp"]  = 0.0

    # Net cash P&L
    out["net_pnl_gbp"]    = out["gross_pnl_gbp"] - out["spread_cost_gbp"]

    # Net % vs notional (s*entry_px) — for unlevered costed equity
    out["net_return_pct_est"]   = out["net_pnl_gbp"] / (s * out["entry_px"])
    return out

# ========== Build non-levered (costed) daily from per-trade totals ==========
def build_costed_portfolio_daily(df_in: pd.DataFrame,
                                 trades_with_costs: pd.DataFrame) -> pd.Series:
    """Net % vs notional (costs included), equal-weight overlaps, using OR's returns."""
    if trades_with_costs.empty:
        return pd.Series(0.0, index=df_in.index, dtype="float64")

    def series_from_trade(entry_day, exit_day, net_total_ret):
        s = pd.Series(index=df_in.index, dtype="float64")
        entry_pos = df_in.index.get_loc(entry_day)
        exit_pos  = df_in.index.get_loc(exit_day)
        if exit_pos <= entry_pos:
            return s
        ret_win = df_in["RET"].iloc[entry_pos+1:exit_pos+1].astype(float).copy()
        if ret_win.empty:
            return s
        gross_raw = (1.0 + ret_win).prod()
        desired   = 1.0 + float(net_total_ret)
        if gross_raw != 0.0:
            last = ret_win.index[-1]
            ret_win.loc[last] = (1.0 + ret_win.loc[last]) * (desired / gross_raw) - 1.0
        s.loc[ret_win.index] = ret_win.values
        return s

    cols = [series_from_trade(r["entry"], r["exit"], r["net_return_pct_est"])
            for _, r in trades_with_costs.iterrows()]
    contrib = pd.concat(cols, axis=1)
    return contrib.mean(axis=1, skipna=True).fillna(0.0).astype("float64")

# ========== Base run ==========
base_results, base_daily_raw, base_sharpe_raw, extras = run_strategy(
    df, BASE_PARAMS, EVENT_DATES, EVENT_BLACKOUT_PRE, EVENT_BLACKOUT_POST
)

# Summaries (raw)
n_trades = len(base_results)
avg_trade_return = base_results["return"].mean() if n_trades else np.nan
annualized = (1+avg_trade_return)**(252/BASE_PARAMS["holding"]) - 1 if pd.notna(avg_trade_return) else np.nan
print("Number of trades:", n_trades)
print("Avg return per trade (raw):", avg_trade_return)
print("Win rate (raw):", (base_results["return"] > 0).mean() if n_trades else np.nan)
print("Annualized (raw avg trade → ann.):", annualized)
print("Sharpe (raw portfolio daily):", base_sharpe_raw)

# ----- Costs & daily series (non-levered only) -----
if not base_results.empty:
    results_costed = attach_costs_rates(base_results, df["PX"].astype(float), COSTS)
    daily_nonlev   = build_costed_portfolio_daily(df, results_costed)

    # Save trade CSV (non-levered, with costs)
    csv_nonlev = OUT_DIR / f"FB_trades_nonlevered_costed_{TS}.csv"
    tmp = results_costed.copy()
    for c in ["signal_day","entry","exit"]:
        tmp[c] = pd.to_datetime(tmp[c]).dt.strftime("%Y-%m-%d")
    tmp.to_csv(csv_nonlev, index=False, float_format="%.6f")
    savefile(csv_nonlev, "Trades (non-levered, costed)")

    # ====== GRAPH 1: FULL-SAMPLE equity curves (rebased to 1) ======
    eq_nonlev = (1.0 + daily_nonlev.fillna(0.0)).cumprod()
    eq_sx5e   = (1.0 + df["STOXX_ret"].fillna(0.0)).cumprod()
    eq_cac    = (1.0 + df["CAC_ret"].fillna(0.0)).cumprod()

    fig = plt.figure(figsize=(11,6))
    plt.plot(eq_nonlev.index, eq_nonlev.values, label="Strategy on OR (NET non-levered, costed)", linewidth=2.2)
    plt.plot(eq_sx5e.index,   eq_sx5e.values,   label="EURO STOXX 50 (Buy & Hold)", linewidth=1.8)
    plt.plot(eq_cac.index,    eq_cac.values,    label="CAC40 (Buy & Hold)", linewidth=1.8)
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.title("Cumulative Returns (Full Sample, rebased to 1.0)")
    plt.xlabel("Date"); plt.ylabel("Cumulative Growth (rebased)")
    plt.legend(); plt.tight_layout()
    savefig(fig, "equity_fullsample_compare_OR_nonlevered_costed")

    # ====== GRAPH 2: OOS equity curves (rebased to 1 at OOS start) ======
    oos_start = TRAIN_END + pd.Timedelta(days=1)
    idx_oos = df.index[df.index >= oos_start]

    def rebase_to_one(series, idx_target):
        s = series.reindex(idx_target).ffill().bfill()
        base = float(s.iloc[0]) if len(s) else 1.0
        return s / (base if base != 0 else 1.0)

    s_nonlev_oos = rebase_to_one(eq_nonlev, idx_oos)
    s_sx5e_oos   = rebase_to_one(eq_sx5e, idx_oos)
    s_cac_oos    = rebase_to_one(eq_cac, idx_oos)

    fig = plt.figure(figsize=(11,6))
    plt.plot(s_nonlev_oos.index, s_nonlev_oos.values, label="Strategy on OR (NET non-levered, costed)", linewidth=2.2)
    plt.plot(s_sx5e_oos.index,   s_sx5e_oos.values,   label="EURO STOXX 50 (Buy & Hold)", linewidth=1.8)
    plt.plot(s_cac_oos.index,    s_cac_oos.values,    label="CAC40 (Buy & Hold)", linewidth=1.8)
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.title(f"Cumulative Returns (OOS, rebased to 1 @ {oos_start.date()})")
    plt.xlabel("Date"); plt.ylabel("Cumulative Growth (rebased)")
    plt.legend(); plt.tight_layout()
    savefig(fig, "equity_oos_compare_OR_nonlevered_costed")

    # ====== GRAPH 3: Multi-path trade plot on OR ======
    LAG_PRE = 5
    H = BASE_PARAMS["holding"]
    t_grid = np.arange(-LAG_PRE, H+1, dtype=int)
    paths = []

    px = df["PX"].astype(float)
    for _, r in results_costed.iterrows():
        entry = pd.to_datetime(r["entry"]); exit_ = pd.to_datetime(r["exit"])
        if entry not in df.index:
            continue
        epos = df.index.get_loc(entry)
        idxs = (epos + t_grid).clip(0, len(df.index)-1)
        dates = df.index[idxs]
        base_px = float(px.loc[entry])
        series_px = px.loc[dates].values.astype(float)
        cum = series_px / base_px - 1.0
        x_exit = df.index.get_loc(exit_)
        valid = (idxs <= x_exit)
        path = np.where(valid, cum, np.nan)
        paths.append(path)

    if paths:
        M = np.vstack(paths)
        mean_path = np.nanmean(M, axis=0)

        fig = plt.figure(figsize=(11,6))
        for row in M:
            plt.plot(t_grid, row - row[t_grid==0], alpha=0.15)  # rebase to 0 at t=0 (entry)
        plt.plot(t_grid, mean_path - mean_path[t_grid==0], linewidth=3, label="Mean path")
        plt.axvline(0, linestyle="--", linewidth=1)
        plt.title(f"Trade Paths on OR (t = 0 entry; window t=-{LAG_PRE}..+{H})")
        plt.xlabel("t (trading days)"); plt.ylabel("Return vs entry (rebased to 0 at t=0)")
        plt.legend(); plt.tight_layout()
        savefig(fig, "trade_multipath_rebased_OR")

    # ====== GRAPH 4: Distribution of per-trade returns (non-levered, costed) ======
    r = results_costed["net_return_pct_est"].astype(float).dropna().values
    if r.size > 0:
        mu, sigma = float(np.mean(r)), float(np.std(r, ddof=1))
        xs = np.linspace(min(r.min(), mu-4*sigma), max(r.max(), mu+4*sigma), 400)
        pdf = (1.0/(sigma*sqrt(2*pi))) * np.exp(-0.5*((xs-mu)/sigma)**2) if sigma > 0 else np.zeros_like(xs)

        fig = plt.figure(figsize=(10,5))
        plt.hist(r, bins=30, density=True, alpha=0.6, label="Per-trade returns (NET non-levered, costed) — OR")
        if sigma > 0:
            plt.plot(xs, pdf, linewidth=2.0, label=f"N({mu:.2%}, {sigma:.2%})")
        plt.title("Distribution of Per-Trade Returns (NET non-levered, costed) — OR")
        plt.xlabel("Return"); plt.ylabel("Density")
        plt.legend(); plt.tight_layout()
        savefig(fig, "trade_return_distribution_nonlevered_costed_OR")

# ========== Out-of-sample split (robust to missing labels) ==========
if not df.empty:
    df_train = df[df.index <= TRAIN_END].copy()
    df_test  = df[df.index >  TRAIN_END].copy()

    tr_res, tr_daily, tr_sharpe, _ = run_strategy(
        df_train, BASE_PARAMS, EVENT_DATES, EVENT_BLACKOUT_PRE, EVENT_BLACKOUT_POST
    )
    te_res, te_daily, te_sharpe, _ = run_strategy(
        df_test,  BASE_PARAMS, EVENT_DATES, EVENT_BLACKOUT_PRE, EVENT_BLACKOUT_POST
    )

    print("\n--- Out-of-sample split (raw) ---")
    print(f"Train (<= {TRAIN_END.date()}): trades={len(tr_res)}, Sharpe={tr_sharpe:.3f}")
    print(f"Test  (>  {TRAIN_END.date()}): trades={len(te_res)}, Sharpe={te_sharpe:.3f}")

# ========== Parameter grid (optional; raw engine for speed) ==========
if RUN_GRID:
    grid = {
        "holding":          [20, 30, 40],
        "stop_loss_pct":    [0.03, 0.05, 0.07],
        "spread_std_mult":  [1.5, 2.0, 2.5],
        "idx_std_mult":     [1.0, 1.5, 2.0],
        "entry_window_fwd": [10, 20, 30],
        "cooldown_days":    [10, 15],
    }
    keys, vals = list(grid.keys()), list(grid.values())

    rows = []
    for combo in product(*vals):
        p = dict(zip(keys, combo))
        res, daily, sh, _ = run_strategy(df, p, EVENT_DATES, EVENT_BLACKOUT_PRE, EVENT_BLACKOUT_POST)
        trades = len(res)
        win    = (res["return"] > 0).mean() if trades else np.nan
        rows.append({**p, "sharpe": sh, "trades": trades, "win_rate": win})
    grid_df = pd.DataFrame(rows).sort_values(["sharpe","trades"], ascending=[False, False])
    grid_csv = OUT_DIR / f"grid_results_{TS}.csv"
    grid_df.to_csv(grid_csv, index=False)
    savefile(grid_csv, "Grid results")

# ========== END ==========
