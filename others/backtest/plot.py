from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.bt import BacktestResult
from backtest.performance import Performance


class Plotter:
    def __init__(self, result: BacktestResult) -> None:
        self.result = result

    @staticmethod
    def _q_key(label: str) -> int:
        return int(str(label).lstrip("q")) if str(label).lstrip("q").isdigit() else 0

    @staticmethod
    def _sorted_cols(data: pd.DataFrame) -> pd.DataFrame:
        cols = sorted(list(data.columns), key=Plotter._q_key)
        return data[cols]

    @staticmethod
    def _color_map(cols: list[str]) -> dict[str, tuple]:
        if not cols:
            return {}

        q_min = f"q{min(Plotter._q_key(c) for c in cols)}"
        q_max = f"q{max(Plotter._q_key(c) for c in cols)}"
        highlight = {q_min: "#E53935", q_max: "#1E40AF"}

        others = [c for c in cols if c not in highlight]
        gray_levels = np.linspace(0.35, 0.65, max(1, len(others)))
        gray_colors = [plt.get_cmap("Greys")(g) for g in gray_levels]
        gray_map = dict(zip(others, gray_colors))

        cmap: dict[str, tuple] = {}
        for c in cols:
            cmap[c] = highlight.get(c, gray_map.get(c, "#B0B0B0"))
        return cmap

    def _plot_frame(self, data: pd.DataFrame, *, ax, title: str, ylabel: str, bm: Optional[pd.Series] = None):
        data = self._sorted_cols(data)
        cols = list(data.columns)
        colors = self._color_map(cols)

        if cols:
            q_min = f"q{min(self._q_key(c) for c in cols)}"
            q_max = f"q{max(self._q_key(c) for c in cols)}"
            highlight = {q_min, q_max}
        else:
            highlight = set()

        for col in cols:
            color = colors.get(col, "#B0B0B0")
            alpha = 0.95 if col in highlight else 0.7
            lw = 2.2 if col in highlight else 1.6
            ax.plot(data.index, data[col], label=col, color=color, linewidth=lw, alpha=alpha)

        if bm is not None:
            label = bm.name or "bm"
            ax.plot(bm.index, bm, color="#111111", linestyle="--", linewidth=2.4, alpha=0.9, label=label)

        ax.set_title(title, fontsize=12, fontweight="normal", loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Date")
        ax.grid(True, color="#D0D7DE", linewidth=0.8, alpha=0.5)
        ax.axhline(0, color="#9CA3AF", linewidth=0.8, alpha=0.6)
        ax.margins(x=0)
        ax.legend(title=None, ncol=2, frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#9CA3AF")
        ax.spines["bottom"].set_color("#9CA3AF")
        ax.tick_params(colors="#374151")
        return ax

    def plot_cumulative(self, *, ax=None):
        data = self.result.cumulative_return
        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
        bm = None
        if self.result.benchmark is not None:
            bm = self.result.benchmark / self.result.benchmark.iloc[0] - 1.0
        self._plot_frame(data, ax=ax, title="Cumulative Return by Quantile", ylabel="Return", bm=bm)
        return ax

    def plot_drawdown(self, *, ax=None):
        data = self.result.drawdown
        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
        bm = None
        if self.result.benchmark is not None:
            peak = self.result.benchmark.cummax()
            bm = self.result.benchmark / peak - 1.0
        self._plot_frame(data, ax=ax, title="Drawdown by Quantile", ylabel="Drawdown", bm=bm)
        return ax

    def plot_summary(self, *, figsize: tuple[int, int] = (12, 7)):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize, constrained_layout=True)
        self.plot_cumulative(ax=axes[0])
        self.plot_drawdown(ax=axes[1])
        return fig, axes

    def plot_excess_and_hist(self, *, figsize: tuple[int, int] = (12, 6)):
        if self.result.benchmark is None:
            raise ValueError("Benchmark series is required for excess return plot.")

        equity = self.result.equity_curve
        perf = Performance(equity, self.result.benchmark)
        annual_excess = perf.annual_excess_returns()
        if annual_excess is None or annual_excess.empty:
            raise ValueError("Annual excess return data is empty.")

        q_cols = [c for c in equity.columns if str(c).startswith("q")]
        if not q_cols:
            raise ValueError("No quantile columns found in equity_curve.")
        q_min = f"q{min(self._q_key(c) for c in q_cols)}"
        q_max = f"q{max(self._q_key(c) for c in q_cols)}"

        ann = annual_excess[[q_min, q_max]].copy()

        monthly = equity.resample("ME").last().pct_change().dropna(how="all")
        bm_monthly = self.result.benchmark.resample("ME").last().pct_change().dropna()

        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        ax_bar = axes[0]
        x = np.arange(len(ann.index))
        width = 0.38
        ax_bar.bar(x - width / 2, ann[q_min] * 100.0, width=width, color="#E53935", label=q_min)
        ax_bar.bar(x + width / 2, ann[q_max] * 100.0, width=width, color="#1E40AF", label=q_max)
        ax_bar.axhline(0, color="#9CA3AF", linewidth=0.8, alpha=0.7)
        ax_bar.set_title("Annual Excess Return (vs BM)", fontsize=12, fontweight="normal", loc="left")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(ann.index.astype(str), rotation=45, ha="right")
        ax_bar.set_ylabel("Excess Return (%)")
        ax_bar.grid(True, axis="y", color="#D0D7DE", linewidth=0.8, alpha=0.6)
        ax_bar.legend(frameon=False, fontsize=9)

        ax_hist = axes[1]
        bins = 30
        ax_hist.hist(monthly[q_min] * 100.0, bins=bins, alpha=0.7, color="#E53935", label=q_min)
        ax_hist.hist(monthly[q_max] * 100.0, bins=bins, alpha=0.7, color="#1E40AF", label=q_max)
        ax_hist.hist(bm_monthly * 100.0, bins=bins, alpha=0.45, color="#111111", label="bm")
        ax_hist.set_title("Monthly Return Distribution", fontsize=12, fontweight="normal", loc="left")
        ax_hist.set_xlabel("Monthly Return (%)")
        ax_hist.set_ylabel("Frequency")
        ax_hist.grid(True, axis="y", color="#D0D7DE", linewidth=0.8, alpha=0.6)
        ax_hist.legend(frameon=False, fontsize=9)

        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#9CA3AF")
            ax.spines["bottom"].set_color("#9CA3AF")
            ax.tick_params(colors="#374151")

        return fig, axes


    def plot_rolling_sharpe(
        self,
        *,
        window: int = 252,
        risk_free: float = 0.0,
        figsize: tuple[int, int] = (12, 4),
    ):
        equity = self.result.equity_curve
        daily = equity.pct_change().dropna(how="all")
        if daily.empty:
            raise ValueError("Daily returns are empty.")

        rf_daily = float(risk_free) / 252.0
        excess = daily.sub(rf_daily)
        roll_mean = excess.rolling(window).mean()
        roll_std = excess.rolling(window).std(ddof=0)
        sharpe = roll_mean.div(roll_std).mul(np.sqrt(252))

        q_cols = [c for c in sharpe.columns if str(c).startswith("q")]
        if q_cols:
            q_min = f"q{min(self._q_key(c) for c in q_cols)}"
            q_max = f"q{max(self._q_key(c) for c in q_cols)}"
            keep = [c for c in [q_min, q_max] if c in sharpe.columns]
        else:
            keep = []

        if self.result.benchmark is not None:
            bm = self.result.benchmark
            bm_daily = bm.pct_change().dropna()
            bm_excess = bm_daily.sub(rf_daily)
            bm_sharpe = bm_excess.rolling(window).mean().div(bm_excess.rolling(window).std(ddof=0)).mul(np.sqrt(252))
            sharpe = sharpe.join(bm_sharpe.rename("bm"), how="outer")
            keep.append("bm")

        if keep:
            sharpe = sharpe[keep]
        colors = {"q1": "#E53935", "q5": "#1E40AF", "bm": "#111111"}

        fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        for col in sharpe.columns:
            color = colors.get(col, "#B0B0B0")
            alpha = 0.95
            lw = 2.2 if col in {"q1", "q5", "bm"} else 1.6
            ax.plot(sharpe.index, sharpe[col], label=col, color=color, linewidth=lw, alpha=alpha)

        ax.set_title(f"Rolling Sharpe ({window}D)", fontsize=12, fontweight="normal", loc="left")
        ax.set_ylabel("Sharpe")
        ax.set_xlabel("Date")
        ax.grid(True, color="#D0D7DE", linewidth=0.8, alpha=0.5)
        ax.axhline(0, color="#9CA3AF", linewidth=0.8, alpha=0.6)
        ax.margins(x=0)
        ax.legend(title=None, ncol=2, frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#9CA3AF")
        ax.spines["bottom"].set_color("#9CA3AF")
        ax.tick_params(colors="#374151")
        return fig, ax

    def plot_rolling_beta(
        self,
        *,
        window: int = 252,
        figsize: tuple[int, int] = (12, 4),
    ):
        if self.result.benchmark is None:
            raise ValueError("Benchmark series is required for rolling beta.")

        equity = self.result.equity_curve
        daily = equity.pct_change().dropna(how="all")
        bm_daily = self.result.benchmark.pct_change().dropna()

        aligned = daily.join(bm_daily.rename("bm"), how="inner")
        if aligned.empty:
            raise ValueError("No overlapping returns with benchmark.")

        bm_var = aligned["bm"].rolling(window).var(ddof=0)
        betas = {}
        for col in [c for c in equity.columns if str(c).startswith("q")]:
            cov = aligned[col].rolling(window).cov(aligned["bm"])
            betas[col] = cov.div(bm_var)
        beta = pd.DataFrame(betas, index=aligned.index)

        q_cols = [c for c in beta.columns if str(c).startswith("q")]
        if q_cols:
            q_min = f"q{min(self._q_key(c) for c in q_cols)}"
            q_max = f"q{max(self._q_key(c) for c in q_cols)}"
            keep = [c for c in [q_min, q_max] if c in beta.columns]
        else:
            keep = []
        if keep:
            beta = beta[keep]

        colors = {"q1": "#E53935", "q5": "#1E40AF"}
        fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        for col in beta.columns:
            color = colors.get(col, "#B0B0B0")
            ax.plot(beta.index, beta[col], label=col, color=color, linewidth=2.2, alpha=0.95)

        ax.set_title(f"Rolling Beta ({window}D) vs BM", fontsize=12, fontweight="normal", loc="left")
        ax.set_ylabel("Beta")
        ax.set_xlabel("Date")
        ax.grid(True, color="#D0D7DE", linewidth=0.8, alpha=0.5)
        ax.axhline(1.0, color="#9CA3AF", linewidth=0.8, alpha=0.6, linestyle="--")
        ax.margins(x=0)
        ax.legend(title=None, ncol=2, frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#9CA3AF")
        ax.spines["bottom"].set_color("#9CA3AF")
        ax.tick_params(colors="#374151")
        return fig, ax
