"""Rebuild the three report charts from derived daily returns. No WRDS connection required."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Distribution of daily P&L
def profit_histogram(g):
    """Gross dollars for the same 10,000 dollars of exposure each session."""
    profit = 10_000 * g
    edges = np.arange(-100, 105, 5)
    counts = np.histogram(profit, bins=np.r_[-np.inf, edges, np.inf])[0]
    assert counts.sum() == len(profit)
    fig, ax = plt.subplots(figsize=(8.4, 3.45))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.85", lw=.5)
    ax.bar(edges[:-1], counts[1:-1], width=5, align="edge",
           color="0.66", edgecolor="0.18", lw=.55)
    ax.axvline(0, color="black", lw=.8)
    # Detached end bars pool the two tails. They have no fixed bin width.
    for loc, height, label in [(-115, counts[0], "below −100"),
                               (115, counts[-1], "at least 100")]:
        ax.bar(loc, height, width=5, color="white", edgecolor=".15", lw=.8)
        ax.text(loc, height+10, f"{height}", ha="center", va="bottom", fontsize=10)
        ax.text(loc+(-2 if loc < 0 else 2), height+63, label,
                ha="left" if loc < 0 else "right", fontsize=9.5)
    ax.set(xlim=(-121,121), ylim=(0, max(counts)*1.09), xticks=np.arange(-100,101,25),
           xlabel="Daily gross profit on a fixed $10,000 position (dollars)",
           ylabel="Trading days")
    fig.tight_layout()
    return fig

# Return scatter
def signal_scatter(x, y):
    """The horizontal axis is the signal. The vertical axis is the unsigned market leg."""
    march = (x.index.year == 2020) & (x.index.month == 3)
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    ax.axhline(0, lw=.65, color="0.42")
    ax.axvline(0, lw=.65, color="0.42")
    ax.scatter(100*x[~march], 100*y[~march], color="0.60", lw=0,
               s=6, label="Other sessions", rasterized=False)
    ax.scatter(100*x[march], 100*y[march], s=26, edgecolors="black",
               facecolors="none", lw=1.0, label="March 2020")
    for day, offset in [(13, (7,0)), (18,(7,0)), (16,(7,2))]:
        dt = pd.Timestamp(2020,3,day)
        ax.annotate(f"Mar {day}", (100*x[dt], 100*y[dt]), xytext=offset,
                    textcoords="offset points", va="center", fontsize=10)
    ax.set(xlim=(-10,7), ylim=(-3.2,5.2), xticks=range(-10,7,2),
           yticks=range(-3,6), xlabel="Previous close to 10:00 (%)",
           ylabel="15:30 to close (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=10, borderpad=.1, handletextpad=.3)
    fig.tight_layout()
    return fig

# Month-end wealth
def wealth_chart(d):
    wealth = 100*(1+d[["strategy","r13"]]).cumprod()
    monthly = wealth.groupby(wealth.index.to_period("M")).tail(1)
    monthly.loc[pd.Timestamp("2013-12-31")] = 100.
    monthly = monthly.sort_index()
    fig, ax = plt.subplots(figsize=(8.4,3.6))
    for key, fmt, label in [("strategy","-","Timing rule"), ("r13","--","Always long")]:
        ax.plot(monthly.index, monthly[key], fmt, color="black", lw=1.2, label=label)
    ax.set_ylabel("Portfolio value ($)")
    ax.grid(axis="y", color=".85", lw=.5)
    ax.legend(frameon=False, loc="upper left")
    ax.margins(x=0)
    fig.tight_layout()
    return fig

def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("results", nargs="?", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.results/"daily.csv",index_col="date",parse_dates=True)
    assert len(d) == 2989 and d.index.is_unique and d.index.is_monotonic_increasing
    assert np.allclose(d.strategy, np.where(d.r1>0, d.r13, -d.r13))
    plt.rcParams.update({"font.family":"serif","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False})
    for key, fig in [("1_distribution", profit_histogram(d.strategy)),
                     ("2_signal", signal_scatter(d.r1, d.r13)),
                     ("3_wealth", wealth_chart(d))]:
        fig.savefig(args.out/(key+".pdf"))
        fig.savefig(args.out/(key+".png"), dpi=160)
        plt.close(fig)
    pnl=10_000*d.strategy
    edges=np.arange(-100,105,5)
    bins=np.r_[-np.inf,edges,np.inf]
    n=np.histogram(pnl,bins=bins)[0]
    pd.DataFrame({"lower_inclusive":bins[:-1],"upper_exclusive":bins[1:],
                  "days":n}).to_csv(args.out/"distribution.csv",index=False)
    print("Days with gains, losses, zero", (pnl>0).sum(),(pnl<0).sum(),(pnl==0).sum())
    print("Gross mean and median in dollars",pnl.mean(),pnl.median())
    print("Mean after spread allowance in dollars",10_000*d.spread_proxy_net.mean())

if __name__=="__main__":
    main()
