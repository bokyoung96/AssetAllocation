from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from backtest.tools import _ensure_datetime_index


class Performance:
    def __init__(
        self,
        equity: pd.DataFrame,
        benchmark: Optional[pd.Series] = None,
        *,
        risk_free: float = 0.0,
        periods_per_year: int = 252,
    ) -> None:
        self.equity = _ensure_datetime_index(self._to_frame(equity))
        self.benchmark = benchmark
        self.risk_free = float(risk_free)
        self.periods_per_year = int(periods_per_year)

    @staticmethod
    def _to_frame(data: pd.DataFrame | pd.Series, label: str = "bm") -> pd.DataFrame:
        if isinstance(data, pd.Series):
            name = data.name or label
            return data.to_frame(name=name)
        return data.copy()

    @staticmethod
    def _returns(equity: pd.DataFrame) -> pd.DataFrame:
        return equity.pct_change().dropna(how="all")

    @staticmethod
    def _cumulative_return(equity: pd.DataFrame | pd.Series) -> pd.Series:
        eq = Performance._to_frame(equity)
        return eq.iloc[-1] / eq.iloc[0] - 1.0

    @staticmethod
    def _drawdown(equity: pd.DataFrame | pd.Series) -> pd.DataFrame:
        eq = Performance._to_frame(equity)
        peak = eq.cummax()
        return eq / peak - 1.0

    @staticmethod
    def _max_drawdown(equity: pd.DataFrame | pd.Series) -> pd.Series:
        dd = Performance._drawdown(equity)
        return dd.min()

    @staticmethod
    def _cagr(equity: pd.DataFrame | pd.Series) -> pd.Series:
        eq = Performance._to_frame(equity)
        start = eq.index.min()
        end = eq.index.max()
        years = (end - start).days / 365.25 if start is not None and end is not None else 0.0
        if years <= 0:
            return pd.Series({c: np.nan for c in eq.columns})
        return (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0

    @staticmethod
    def _sharpe_ratio(returns: pd.DataFrame, *, risk_free: float = 0.0, periods_per_year: int = 252) -> pd.Series:
        rf_period = risk_free / periods_per_year
        excess = returns - rf_period
        vol = excess.std(ddof=0)
        mean = excess.mean()
        return mean / vol * np.sqrt(periods_per_year)

    @staticmethod
    def _annualized_volatility(returns: pd.DataFrame, *, periods_per_year: int = 252) -> pd.Series:
        return returns.std(ddof=0) * np.sqrt(periods_per_year)

    @staticmethod
    def _hit_ratio(returns: pd.DataFrame) -> pd.Series:
        return (returns > 0).mean()

    def _equity_with_bm(self) -> pd.DataFrame:
        if self.benchmark is None:
            return self.equity
        bm = self._to_frame(self.benchmark)
        return pd.concat([self.equity, bm], axis=1)

    def annual_returns(self) -> pd.DataFrame:
        eq = _ensure_datetime_index(self._equity_with_bm())
        annual = eq.resample("YE").last()
        ret = annual.pct_change().dropna(how="all")
        ret.index = ret.index.year
        ret.index.name = "year"
        return ret

    def annual_excess_returns(self) -> Optional[pd.DataFrame]:
        if self.benchmark is None:
            return None
        eq_ret = self.annual_returns()[self.equity.columns]
        bm_ret = self.annual_returns()[[self._to_frame(self.benchmark).columns[0]]]
        bm_name = bm_ret.columns[0]
        aligned = eq_ret.join(bm_ret, how="inner")
        excess = aligned[eq_ret.columns].sub(aligned[bm_name], axis=0)
        excess.index.name = "year"
        return excess

    def summary(self) -> pd.DataFrame:
        eq = _ensure_datetime_index(self._equity_with_bm())
        rets = self._returns(eq)
        monthly = eq.resample("ME").last()
        monthly_rets = monthly.pct_change().dropna(how="all")

        total_ret = self._cumulative_return(eq)
        cagr_val = self._cagr(eq)
        vol = self._annualized_volatility(rets, periods_per_year=self.periods_per_year)
        sharpe = self._sharpe_ratio(rets, risk_free=self.risk_free, periods_per_year=self.periods_per_year)
        mdd = self._max_drawdown(eq)
        calmar = cagr_val / mdd.abs()
        hit_d = self._hit_ratio(rets)
        hit_m = self._hit_ratio(monthly_rets)
        avg_daily = rets.mean()
        avg_monthly = monthly_rets.mean()
        best_day = rets.max()
        worst_day = rets.min()
        best_month = monthly_rets.max()
        worst_month = monthly_rets.min()

        summary = pd.DataFrame(
            {
                "cumulative_return": total_ret,
                "cagr": cagr_val,
                "volatility": vol,
                "sharpe": sharpe,
                "max_drawdown": mdd,
                "calmar": calmar,
                "hit_ratio_daily": hit_d,
                "hit_ratio_monthly": hit_m,
                "avg_daily_return": avg_daily,
                "avg_monthly_return": avg_monthly,
                "best_day": best_day,
                "worst_day": worst_day,
                "best_month": best_month,
                "worst_month": worst_month,
                "start": eq.index.min(),
                "end": eq.index.max(),
                "n_days": rets.count(),
                "n_months": monthly_rets.count(),
            }
        )
        summary.index.name = "series"
        return summary

    def print_summary(self, *, decimals: int = 2):
        df = self.summary().copy()
        fmt_pct = [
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
        for col in fmt_pct:
            if col in df.columns:
                df[col] = df[col] * 100.0
        df = df.round(decimals)
        print(df)

        print("\nAnnual returns (%)")
        ann = (self.annual_returns() * 100.0).round(decimals)
        print(ann)
        ex = self.annual_excess_returns()
        if ex is not None:
            print("\nAnnual excess returns (%)")
            print((ex * 100.0).round(decimals))
