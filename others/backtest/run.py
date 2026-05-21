from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

BACKTEST_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKTEST_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backtest.bt import Backtest, BacktestParams, BacktestResult
from backtest.performance import Performance
from backtest.profile import ScoreSource, StrategyKey, strategy_profile
from reporting import RepOpt, ReportPipeline, ReportPipelineConfig
from root import TFT_REPORTS_DIR, TRANSFORMER_REPORTS_DIR


@dataclass(frozen=True)
class RunConfig:
    strategy: StrategyKey = StrategyKey.TFT
    pct: int | None = None
    score_tag: str | int | None = None  # when set, overrides strategy/pct tag
    weight_scheme: str = "equal"  # "equal" or "cap"
    show_plots: bool = True
    report_mode: str = "TEST"
    report_timeframe: str = "MEDIUM"
    report_max_splits: int | None = None
    report_max_batches: int | None = None
    report_opt: RepOpt = RepOpt.REL
    report_policy: str = "never"  # "always", "if_missing", "never"
    reports_dir: Path | None = None
    save_dpi: int = 140

    def to_params(self) -> BacktestParams:
        profile = strategy_profile(self.strategy)
        tag = self.score_tag if self.score_tag is not None else profile.score_tag(self.pct)
        return BacktestParams(
            score_source=profile.source,
            score_tag=tag,
            weight_scheme=self.weight_scheme,
        )


class Run:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.params = cfg.to_params()
        self.source = ScoreSource.parse(self.params.score_source, default=ScoreSource.TRANSFORMER)
        self.out_dir: Path | None = None

    def run(self) -> None:
        result = Backtest(self.params).run()
        self.out_dir = self._make_out_dir(result)
        perf = self._perf(result)
        pipeline = ReportPipeline(self._pipeline_config())
        pipeline.run(res=result, perf=perf)

    def _make_out_dir(self, res: BacktestResult) -> Path:
        if self.cfg.reports_dir is not None:
            base = Path(self.cfg.reports_dir)
        else:
            base_by_source = {
                ScoreSource.TFT: TFT_REPORTS_DIR,
                ScoreSource.TRANSFORMER: TRANSFORMER_REPORTS_DIR,
            }
            base = base_by_source[self.source]

        score_tag = Path(res.score_path).stem if res.score_path is not None else str(self.params.score_tag)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{self.source.value}_{score_tag}_{stamp}"
        out = (base / run_id).resolve()
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _perf(self, res: BacktestResult) -> Performance:
        perf = Performance(res.equity_curve, res.benchmark)
        perf.print_summary()
        return perf

    def _pipeline_config(self) -> ReportPipelineConfig:
        if self.out_dir is None:
            raise RuntimeError("Report directory is not initialized.")

        return ReportPipelineConfig(
            out_dir=self.out_dir,
            strategy=self.cfg.strategy.value,
            source=self.source,
            score_tag=self.params.score_tag,
            weight_scheme=str(self.params.weight_scheme),
            trade_cost_bps=float(self.params.trade_cost_bps),
            show_plots=self.cfg.show_plots,
            report_mode=self.cfg.report_mode,
            report_timeframe=self.cfg.report_timeframe,
            report_max_splits=self.cfg.report_max_splits,
            report_max_batches=self.cfg.report_max_batches,
            report_opt=self.cfg.report_opt,
            report_policy=self.cfg.report_policy,
            save_dpi=self.cfg.save_dpi,
        )


if __name__ == "__main__":
    Run(RunConfig()).run()
