from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from backtest.bt import BacktestResult
from backtest.performance import Performance
from backtest.plot import Plotter
from backtest.profile import ScoreSource
from .direction import RepOpt, run_report
from .views import View


@dataclass(frozen=True)
class ReportPipelineConfig:
    out_dir: Path
    strategy: str
    source: ScoreSource
    score_tag: str | int
    weight_scheme: str
    trade_cost_bps: float
    show_plots: bool = True
    report_mode: str = "TEST"
    report_timeframe: str = "MEDIUM"
    report_max_splits: int | None = None
    report_max_batches: int | None = 2
    report_opt: RepOpt = RepOpt.REL
    report_policy: str = "if_missing"
    save_dpi: int = 140


@dataclass(frozen=True)
class ReportArtifacts:
    report_dir: Path
    report_md: Path
    report_pdf: Path
    plots: tuple[Path, ...]


class ReportPipeline:
    def __init__(self, cfg: ReportPipelineConfig):
        self.cfg = cfg

    def run(self, *, res: BacktestResult, perf: Performance) -> ReportArtifacts:
        self._maybe_generate_direction_report(res)
        saved = self._save_plots(res)
        pdf_path = self._write_pdf_report(perf=perf, saved=saved)
        md_path = self._write_markdown_report(perf=perf, saved=saved)

        print(f"saved reports -> {self.cfg.out_dir}")
        print(f"saved plots   -> {len(saved)} files")
        print(f"saved pdf     -> {pdf_path}")
        print(f"saved report  -> {md_path}")

        if self.cfg.show_plots:
            plt.show()
        else:
            plt.close("all")

        return ReportArtifacts(
            report_dir=self.cfg.out_dir,
            report_md=md_path,
            report_pdf=pdf_path,
            plots=tuple(saved),
        )

    def _save_fig(self, fig, name: str) -> Path:
        path = self.cfg.out_dir / f"{name}.png"
        fig.savefig(path, dpi=int(self.cfg.save_dpi), bbox_inches="tight")
        return path

    def _save_plot_figure(self, *, fig, name: str, saved: list[Path]) -> None:
        saved.append(self._save_fig(fig, name))
        if not self.cfg.show_plots:
            plt.close(fig)

    @staticmethod
    def _to_markdown_table(df) -> str:
        try:
            return df.to_markdown()
        except Exception:
            return df.to_string()

    def _save_plots(self, res: BacktestResult) -> list[Path]:
        saved: list[Path] = []
        plotter = Plotter(res)
        fig, _ = plotter.plot_summary()
        self._save_plot_figure(fig=fig, name="01_backtest_summary", saved=saved)
        fig, _ = plotter.plot_excess_and_hist()
        self._save_plot_figure(fig=fig, name="02_excess_and_hist", saved=saved)
        fig, _ = plotter.plot_rolling_sharpe()
        self._save_plot_figure(fig=fig, name="03_rolling_sharpe", saved=saved)
        fig, _ = plotter.plot_rolling_beta()
        self._save_plot_figure(fig=fig, name="04_rolling_beta", saved=saved)

        if self.cfg.source == ScoreSource.TFT and res.score_path is not None:
            view = View.from_score_path(res.score_path)
            names = [
                "05_interpret_mean",
                "06_interpret_by_year",
                "07_interpret_by_month",
                "08_interpret_by_date",
            ]
            for i, item in enumerate(view.interpretation.plot_all()):
                fig = item[0]
                name = names[i] if i < len(names) else f"interpret_{i + 1:02d}"
                self._save_plot_figure(fig=fig, name=name, saved=saved)

            direction = view.direction
            if direction.is_ready:
                fig, _ = direction.plot_summary()
                self._save_plot_figure(fig=fig, name="09_direction_summary", saved=saved)
                fig, _ = direction.plot_realized_return_corr()
                self._save_plot_figure(fig=fig, name="10_realized_return_corr", saved=saved)
                if direction.is_past_ready:
                    fig, _ = direction.plot_past_vs_relation()
                    self._save_plot_figure(fig=fig, name="11_past_vs_relation", saved=saved)

        return saved

    def _maybe_generate_direction_report(self, res: BacktestResult) -> None:
        if self.cfg.source != ScoreSource.TFT or res.score_path is None:
            return

        policy = str(self.cfg.report_policy).strip().lower()
        if policy not in {"always", "if_missing", "never"}:
            raise ValueError("report_policy must be one of: 'always', 'if_missing', 'never'.")

        rep_view = View.from_score_path(res.score_path).direction
        has_existing = rep_view.is_ready

        if policy == "never":
            print("skip direction report generation (report_policy=never)")
            return
        if policy == "if_missing" and has_existing:
            print(f"use existing direction report -> {rep_view.paths.report_all_path}")
            return

        rep = run_report(
            mode=self.cfg.report_mode,
            timeframe=self.cfg.report_timeframe,
            max_splits=self.cfg.report_max_splits,
            max_batches=self.cfg.report_max_batches,
            opt=self.cfg.report_opt,
        )
        print(f"saved direction report -> {rep.all}")

    @staticmethod
    def _cover_figure(
        *,
        strategy: str,
        source: str,
        score_tag: str | int,
        report_policy: str,
        weight_scheme: str,
        trade_cost_bps: float,
        generated_at: str,
    ) -> plt.Figure:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 8.3), constrained_layout=True)
        ax.axis("off")
        ax.text(0.02, 0.92, "Backtest Report", fontsize=28, fontweight="bold", ha="left", va="top")
        ax.text(0.02, 0.82, f"Generated: {generated_at}", fontsize=11, color="#4B5563", ha="left")
        lines = [
            f"strategy: {strategy}",
            f"source: {source}",
            f"score_tag: {score_tag}",
            f"report_policy: {report_policy}",
            f"weight_scheme: {weight_scheme}",
            f"trade_cost_bps: {trade_cost_bps:.2f}",
        ]
        y = 0.72
        for line in lines:
            ax.text(0.02, y, line, fontsize=12, ha="left", va="top")
            y -= 0.07
        return fig

    @staticmethod
    def _snapshot_figure(summary) -> plt.Figure:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 8.3), constrained_layout=True)
        ax.axis("off")
        ax.set_title("Performance Snapshot (q1~q5 + bm)", fontsize=18, fontweight="bold", loc="left")

        row_order = [x for x in ["q1", "q2", "q3", "q4", "q5", "bm"] if x in summary.index]
        col_order = [
            "cumulative_return",
            "cagr",
            "volatility",
            "sharpe",
            "max_drawdown",
            "calmar",
            "hit_ratio_daily",
            "hit_ratio_monthly",
            "avg_daily_return",
            "avg_monthly_return",
            "best_day",
            "worst_day",
            "best_month",
            "worst_month",
        ]
        use_cols = [c for c in col_order if c in summary.columns]
        show = summary.loc[row_order, use_cols].copy()

        pct_cols = {
            "cumulative_return",
            "cagr",
            "volatility",
            "max_drawdown",
            "hit_ratio_daily",
            "hit_ratio_monthly",
            "avg_daily_return",
            "avg_monthly_return",
            "best_day",
            "worst_day",
            "best_month",
            "worst_month",
        }
        for col in show.columns:
            if col in pct_cols:
                show[col] = show[col] * 100.0

        col_label = {
            "cumulative_return": "CumRet%",
            "cagr": "CAGR%",
            "volatility": "Vol%",
            "sharpe": "Sharpe",
            "max_drawdown": "MaxDD%",
            "calmar": "Calmar",
            "hit_ratio_daily": "HitD%",
            "hit_ratio_monthly": "HitM%",
            "avg_daily_return": "AvgD%",
            "avg_monthly_return": "AvgM%",
            "best_day": "BestD%",
            "worst_day": "WorstD%",
            "best_month": "BestM%",
            "worst_month": "WorstM%",
        }
        labels = [col_label.get(c, c) for c in show.columns]

        fmt_df = show.copy()
        for col in fmt_df.columns:
            if col in pct_cols:
                fmt_df[col] = fmt_df[col].map(lambda x: f"{x:.2f}")
            else:
                fmt_df[col] = fmt_df[col].map(lambda x: f"{x:.3f}")

        table = ax.table(
            cellText=fmt_df.values.tolist(),
            rowLabels=list(fmt_df.index),
            colLabels=labels,
            cellLoc="center",
            rowLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1.05, 1.55)

        n_cols = len(labels)
        for j in range(n_cols):
            cell = table[(0, j)]
            cell.set_facecolor("#0F172A")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")

        for i, row_name in enumerate(fmt_df.index, start=1):
            row_color = "#F8FAFC" if i % 2 == 1 else "#EEF2FF"
            if row_name == "q1":
                row_color = "#FEE2E2"
            elif row_name == "q5":
                row_color = "#DBEAFE"
            elif row_name == "bm":
                row_color = "#E5E7EB"
            for j in range(n_cols):
                table[(i, j)].set_facecolor(row_color)
        return fig

    @staticmethod
    def _draw_heatmap(ax, df, *, title: str, cmap: str, vmin: float, vmax: float) -> None:
        show = df.copy()
        show.index = show.index.astype(str)
        show.columns = [str(c) for c in show.columns]
        arr = show.to_numpy(dtype=float)

        im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=15, loc="left")
        ax.set_yticks(np.arange(arr.shape[0]))
        ax.set_yticklabels(show.index, fontsize=10)
        ax.set_xticks(np.arange(arr.shape[1]))
        ax.set_xticklabels(show.columns, fontsize=11, rotation=20, ha="right")
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                value = arr[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9, color="#111827", fontweight="bold")
        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
        cbar.set_label("%", fontsize=10)

    @classmethod
    def _heatmap_figure(cls, df, *, title: str, cmap: str = "RdYlGn", vmin: float = -30.0, vmax: float = 30.0) -> plt.Figure:
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 8.3), constrained_layout=True)
        cls._draw_heatmap(ax, df, title=title, cmap=cmap, vmin=vmin, vmax=vmax)
        return fig

    @staticmethod
    def _image_page(image_path: Path, *, title: str) -> plt.Figure:
        img = mpimg.imread(image_path)
        fig, ax = plt.subplots(1, 1, figsize=(11.7, 8.3), constrained_layout=True)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title, fontsize=14, loc="left")
        return fig

    @staticmethod
    def _pretty_title(path: Path) -> str:
        name = path.stem
        words = name.replace("_", " ").split()
        return " ".join(w.capitalize() for w in words)

    def _write_pdf_report(self, *, perf: Performance, saved: list[Path]) -> Path:
        pdf_path = self.cfg.out_dir / "report.pdf"
        summary = perf.summary().copy()
        annual = (perf.annual_returns() * 100.0).round(2)
        excess = perf.annual_excess_returns()
        excess_show = (excess * 100.0).round(2) if excess is not None else None
        annual_scale = float(np.nanmax(np.abs(annual.to_numpy(dtype=float)))) if annual.size > 0 else 1.0
        annual_scale = max(annual_scale, 1.0)
        excess_scale = 1.0
        if excess_show is not None and len(excess_show) > 0:
            excess_scale = float(np.nanmax(np.abs(excess_show.to_numpy(dtype=float))))
            excess_scale = max(excess_scale, 1.0)

        pages: list[plt.Figure] = []
        pages.append(
            self._cover_figure(
                strategy=self.cfg.strategy,
                source=self.cfg.source.value,
                score_tag=self.cfg.score_tag,
                report_policy=self.cfg.report_policy,
                weight_scheme=self.cfg.weight_scheme,
                trade_cost_bps=self.cfg.trade_cost_bps,
                generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
        )
        pages.append(self._snapshot_figure(summary))
        pages.append(
            self._heatmap_figure(
                annual,
                title="Annual Returns Heatmap (%)",
                cmap="RdYlGn",
                vmin=-annual_scale,
                vmax=annual_scale,
            )
        )
        if excess_show is not None:
            pages.append(
                self._heatmap_figure(
                    excess_show,
                    title="Annual Excess Returns Heatmap (%)",
                    cmap="RdYlGn",
                    vmin=-excess_scale,
                    vmax=excess_scale,
                )
            )

        with PdfPages(pdf_path) as pdf:
            for page in pages:
                pdf.savefig(page, bbox_inches="tight")
                plt.close(page)
            for image_path in saved:
                page = self._image_page(image_path, title=self._pretty_title(image_path))
                pdf.savefig(page, bbox_inches="tight")
                plt.close(page)
        return pdf_path

    def _write_markdown_report(self, *, perf: Performance, saved: list[Path]) -> Path:
        summary = perf.summary().copy()
        annual = perf.annual_returns().copy()
        excess = perf.annual_excess_returns()

        pct_cols = [
            "cumulative_return",
            "cagr",
            "volatility",
            "max_drawdown",
            "hit_ratio_daily",
            "hit_ratio_monthly",
            "avg_daily_return",
            "avg_monthly_return",
            "best_day",
            "worst_day",
            "best_month",
            "worst_month",
        ]
        summary_show = summary.copy()
        for col in pct_cols:
            if col in summary_show.columns:
                summary_show[col] = summary_show[col] * 100.0
        summary_show = summary_show.round(3)
        annual_show = (annual * 100.0).round(3)
        excess_show = (excess * 100.0).round(3) if excess is not None else None

        lines: list[str] = []
        lines.append("# Backtest Report")
        lines.append("")
        lines.append("## Run Info")
        lines.append(f"- strategy: `{self.cfg.strategy}`")
        lines.append(f"- source: `{self.cfg.source.value}`")
        lines.append(f"- score_tag: `{self.cfg.score_tag}`")
        lines.append(f"- report_policy: `{self.cfg.report_policy}`")
        lines.append(f"- weight_scheme: `{self.cfg.weight_scheme}`")
        lines.append(f"- trade_cost_bps: `{self.cfg.trade_cost_bps}`")
        lines.append("")
        lines.append("## Performance Summary (%)")
        lines.append(self._to_markdown_table(summary_show))
        lines.append("")
        lines.append("## Annual Returns (%)")
        lines.append(self._to_markdown_table(annual_show))
        if excess_show is not None:
            lines.append("")
            lines.append("## Annual Excess Returns (%)")
            lines.append(self._to_markdown_table(excess_show))
        lines.append("")
        lines.append("## Saved Plots")
        for path in saved:
            lines.append(f"- `{path.name}`")
        lines.append("- `report.pdf`")

        report_path = self.cfg.out_dir / "report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        return report_path
