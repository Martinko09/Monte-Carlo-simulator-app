# ============================================================
#  Monte Carlo Trade Simulator — QuantConnect Research Notebook
#  Paste each cell block into a separate notebook cell.
#  Compatible with QuantConnect's Research Environment (Python 3.11)
# ============================================================

# ── CELL 1: Imports ─────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

# ── CELL 2: Parameters ──────────────────────────────────────
# Edit these before running the simulation
PARAMS = {
    "win_rate":         0.50,    # e.g. 0.55 = 55%
    "risk_reward":      2.0,     # reward units per 1 unit risked
    "risk_per_trade":   0.01,    # fraction of balance risked each trade (1% = 0.01)
    "starting_balance": 10_000,  # USD
    "trades_per_seq":   100,     # trades in one sequence
    "num_sequences":    500,     # number of Monte Carlo paths
    "ruin_threshold":   0.50,    # sequence is "ruined" if balance drops below this fraction of start
    "random_seed":      None,    # set an int for reproducibility, or None for random
}

# ── CELL 3: Simulation Engine ────────────────────────────────
def run_monte_carlo(p: dict) -> dict:
    rng = np.random.default_rng(p["random_seed"])
    n_seq  = p["num_sequences"]
    n_trade = p["trades_per_seq"]
    wr      = p["win_rate"]
    rr      = p["risk_reward"]
    rpt     = p["risk_per_trade"]
    bal0    = p["starting_balance"]
    ruin_th = p["ruin_threshold"]

    # ── simulate all sequences at once (vectorised) ──────────
    outcomes = rng.random((n_seq, n_trade))          # uniform [0,1)
    wins     = outcomes < wr                          # bool mask

    ret_matrix = np.where(wins, rpt * rr, -rpt)      # per-trade return on balance

    # compound: balance multiplier each step
    mult_matrix = 1.0 + ret_matrix                   # (n_seq, n_trade)
    mult_matrix = np.clip(mult_matrix, 0, None)       # floor at 0 (no negative balance)

    # cumulative product → equity curve (n_seq, n_trade+1)
    cum_mult = np.cumprod(mult_matrix, axis=1)
    ones_col = np.ones((n_seq, 1))
    cum_mult = np.concatenate([ones_col, cum_mult], axis=1)
    equity_curves = bal0 * cum_mult                  # in dollars

    final_bals = equity_curves[:, -1]

    # ── drawdown per sequence ─────────────────────────────────
    running_peak = np.maximum.accumulate(equity_curves, axis=1)
    dd_matrix    = (running_peak - equity_curves) / running_peak
    max_dds      = dd_matrix.max(axis=1)             # worst DD per sequence

    # ── per-sequence total returns ────────────────────────────
    total_rets = (final_bals - bal0) / bal0

    # ── aggregate stats ───────────────────────────────────────
    mean_ret  = total_rets.mean()
    std_ret   = total_rets.std(ddof=1)

    # Sharpe — annualised by sqrt(n_trades); risk-free = 0
    sharpe = (mean_ret / std_ret) * np.sqrt(n_trade) if std_ret > 0 else np.nan

    # Sortino — uses downside deviation only
    neg_rets  = total_rets[total_rets < 0]
    down_dev  = np.sqrt((neg_rets ** 2).mean()) if len(neg_rets) > 0 else 1e-9
    sortino   = (mean_ret / down_dev) * np.sqrt(n_trade)

    # Calmar — mean return / mean max drawdown
    avg_mdd  = max_dds.mean()
    calmar   = mean_ret / avg_mdd if avg_mdd > 0 else np.nan

    # Profit factor (theoretical, from win rate & R:R)
    gross_win  = wr * rr
    gross_loss = (1 - wr) * 1.0
    profit_factor = gross_win / gross_loss if gross_loss > 0 else np.inf

    # Expected value per trade (% of balance)
    ev_per_trade = wr * rpt * rr - (1 - wr) * rpt

    # Ruin: balance fell below ruin_threshold * starting balance at any point
    ruin_mask = (equity_curves.min(axis=1) < bal0 * ruin_th)
    ruin_pct  = ruin_mask.mean() * 100

    # Percentiles of final balance
    pcts = {p: np.percentile(final_bals, p) for p in [5, 10, 25, 50, 75, 90, 95]}

    return {
        "equity_curves": equity_curves,
        "final_bals":    final_bals,
        "max_dds":       max_dds,
        "total_rets":    total_rets,
        "mean_ret":      mean_ret,
        "std_ret":       std_ret,
        "sharpe":        sharpe,
        "sortino":       sortino,
        "calmar":        calmar,
        "profit_factor": profit_factor,
        "ev_per_trade":  ev_per_trade,
        "avg_mdd":       avg_mdd,
        "worst_mdd":     max_dds.max(),
        "ruin_pct":      ruin_pct,
        "percentiles":   pcts,
    }

results = run_monte_carlo(PARAMS)
print("Simulation complete —", PARAMS["num_sequences"], "sequences ×",
      PARAMS["trades_per_seq"], "trades")

# ── CELL 4: Stats Table ───────────────────────────────────────
def print_stats(r: dict, p: dict):
    bal0 = p["starting_balance"]
    pcts = r["percentiles"]
    rows = [
        ("Win Rate",            f"{p['win_rate']*100:.1f}%"),
        ("Risk : Reward",       f"1 : {p['risk_reward']:.2f}"),
        ("Risk Per Trade",      f"{p['risk_per_trade']*100:.2f}%"),
        ("EV Per Trade",        f"{r['ev_per_trade']*100:.3f}%"),
        ("─" * 28,              "─" * 14),
        ("Mean Final Balance",  f"${r['final_bals'].mean():>12,.0f}"),
        ("Median Final Balance",f"${pcts[50]:>12,.0f}"),
        ("Mean Return",         f"{r['mean_ret']*100:+.2f}%"),
        ("Std of Returns",      f"{r['std_ret']*100:.2f}%"),
        ("─" * 28,              "─" * 14),
        ("Sharpe Ratio",        f"{r['sharpe']:.3f}"),
        ("Sortino Ratio",       f"{r['sortino']:.3f}"),
        ("Calmar Ratio",        f"{r['calmar']:.3f}"),
        ("Profit Factor",       f"{r['profit_factor']:.3f}"),
        ("─" * 28,              "─" * 14),
        ("Avg Max Drawdown",    f"{r['avg_mdd']*100:.2f}%"),
        ("Worst Max Drawdown",  f"{r['worst_mdd']*100:.2f}%"),
        (f"Ruin Risk (<{p['ruin_threshold']*100:.0f}%)", f"{r['ruin_pct']:.2f}%"),
        ("─" * 28,              "─" * 14),
        ("P5  Final Balance",   f"${pcts[5]:>12,.0f}"),
        ("P10 Final Balance",   f"${pcts[10]:>12,.0f}"),
        ("P25 Final Balance",   f"${pcts[25]:>12,.0f}"),
        ("P50 Final Balance",   f"${pcts[50]:>12,.0f}"),
        ("P75 Final Balance",   f"${pcts[75]:>12,.0f}"),
        ("P90 Final Balance",   f"${pcts[90]:>12,.0f}"),
        ("P95 Final Balance",   f"${pcts[95]:>12,.0f}"),
    ]
    print(f"\n{'═'*45}")
    print(f"  MONTE CARLO RESULTS  ({PARAMS['num_sequences']} sequences)")
    print(f"{'═'*45}")
    for label, val in rows:
        if label.startswith("─"):
            print(f"  {label}")
        else:
            print(f"  {label:<30} {val:>12}")
    print(f"{'═'*45}\n")

print_stats(results, PARAMS)

# ── CELL 5: Plots ─────────────────────────────────────────────
def plot_results(r: dict, p: dict):
    bal0       = p["starting_balance"]
    curves     = r["equity_curves"]
    n_seq, n_t = curves.shape
    trades_ax  = np.arange(n_t)

    fig = plt.figure(figsize=(16, 11), facecolor="#0f1117")
    gs  = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28,
                   top=0.91, bottom=0.07, left=0.07, right=0.97)

    TEXT   = "#e8e8e8"
    MUTED  = "#888888"
    GRID   = "#1e2130"
    GREEN  = "#1abc9c"
    RED    = "#e74c3c"
    AMBER  = "#f39c12"

    def style_ax(ax):
        ax.set_facecolor("#0f1117")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)

    fig.suptitle("Monte Carlo Trade Simulator", color=TEXT,
                 fontsize=15, fontweight="bold", y=0.97)

    # ── 1. Equity curves ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    sorted_idx = np.argsort(curves[:, -1])
    n_plot     = min(300, n_seq)
    step       = max(1, n_seq // n_plot)
    for i in sorted_idx[::step]:
        rank = np.searchsorted(sorted_idx, i) / n_seq
        if rank < 0.2:
            c, a = RED, 0.12
        elif rank < 0.5:
            c, a = AMBER, 0.10
        else:
            c, a = GREEN, 0.10
        ax1.plot(trades_ax, curves[i], color=c, alpha=a, linewidth=0.6)

    med_idx = sorted_idx[n_seq // 2]
    p5_idx  = sorted_idx[max(0, int(0.05 * n_seq))]
    p95_idx = sorted_idx[min(n_seq - 1, int(0.95 * n_seq))]
    ax1.plot(trades_ax, curves[med_idx],  color=GREEN, linewidth=2.0,
             label="Median (P50)", zorder=5)
    ax1.plot(trades_ax, curves[p5_idx],   color=RED,   linewidth=1.5,
             linestyle="--", label="P5 (5th pct.)", zorder=5)
    ax1.plot(trades_ax, curves[p95_idx],  color="#3498db", linewidth=1.5,
             linestyle="--", label="P95 (95th pct.)", zorder=5)
    ax1.axhline(bal0, color=MUTED, linewidth=1, linestyle=":", alpha=0.7)

    ax1.set_title("Equity Curve Distribution", fontsize=11)
    ax1.set_xlabel("Trade #")
    ax1.set_ylabel("Balance ($)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.legend(fontsize=8, labelcolor=TEXT, facecolor="#1a1d27",
               edgecolor=GRID, loc="upper left")
    style_ax(ax1)

    # ── 2. Final balance histogram ────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    fb  = r["final_bals"]
    bins = min(60, n_seq // 5)
    n, edges, patches = ax2.hist(fb, bins=bins, color=GREEN, alpha=0.75,
                                  edgecolor="#0f1117", linewidth=0.3)
    for patch, left in zip(patches, edges[:-1]):
        patch.set_facecolor(RED if left < bal0 else GREEN)
    ax2.axvline(fb.mean(),         color=AMBER, linewidth=1.5, linestyle="--",
                label=f"Mean ${fb.mean():,.0f}")
    ax2.axvline(np.median(fb),     color=GREEN, linewidth=1.5, linestyle="-",
                label=f"Median ${np.median(fb):,.0f}")
    ax2.axvline(bal0,              color=MUTED,  linewidth=1,  linestyle=":",
                label=f"Start ${bal0:,.0f}")
    ax2.set_title("Final Balance Distribution", fontsize=11)
    ax2.set_xlabel("Final Balance ($)")
    ax2.set_ylabel("Frequency")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.legend(fontsize=8, labelcolor=TEXT, facecolor="#1a1d27", edgecolor=GRID)
    style_ax(ax2)

    # ── 3. Max drawdown histogram ─────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    mdd = r["max_dds"] * 100
    ax3.hist(mdd, bins=bins, color=RED, alpha=0.75,
             edgecolor="#0f1117", linewidth=0.3)
    ax3.axvline(mdd.mean(),   color=AMBER, linewidth=1.5, linestyle="--",
                label=f"Mean {mdd.mean():.1f}%")
    ax3.axvline(np.median(mdd), color="#3498db", linewidth=1.5, linestyle="-",
                label=f"Median {np.median(mdd):.1f}%")
    ax3.set_title("Max Drawdown Distribution", fontsize=11)
    ax3.set_xlabel("Max Drawdown (%)")
    ax3.set_ylabel("Frequency")
    ax3.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
    ax3.legend(fontsize=8, labelcolor=TEXT, facecolor="#1a1d27", edgecolor=GRID)
    style_ax(ax3)

    plt.savefig("monte_carlo_results.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print("Chart saved → monte_carlo_results.png")

plot_results(results, PARAMS)
