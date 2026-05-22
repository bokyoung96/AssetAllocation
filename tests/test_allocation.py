import pandas as pd

from assetallocation.model.allocation import (
    rebalance_calendar_monthly,
    rebalance_fixed_interval,
    rebalance_signal_threshold,
    rebalance_weekly,
    score_to_two_asset_weights,
)


def _daily_weights() -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=45)
    score = pd.Series([i / 1000.0 for i in range(len(idx))], index=idx)
    return score_to_two_asset_weights(score, scale=10.0)


def test_fixed_interval_rebalance_holds_between_20_business_day_updates() -> None:
    weights = _daily_weights()
    out = rebalance_fixed_interval(weights, interval=20)

    assert out.index.equals(weights.index)
    assert out.iloc[0].equals(weights.iloc[0])
    assert out.iloc[1].equals(weights.iloc[0])
    assert out.iloc[19].equals(weights.iloc[0])
    assert out.iloc[20].equals(weights.iloc[20])
    assert out.iloc[21].equals(weights.iloc[20])
    assert out.iloc[40].equals(weights.iloc[40])


def test_calendar_monthly_rebalance_uses_month_end_targets() -> None:
    weights = _daily_weights()
    out = rebalance_calendar_monthly(weights)

    jan_last = weights.loc["2024-01"].index[-1]
    feb_first = weights.loc["2024-02"].index[0]
    feb_last = weights.loc["2024-02"].index[-1]

    assert out.loc[jan_last].equals(weights.loc[jan_last])
    assert out.loc[feb_first].equals(weights.loc[jan_last])
    assert out.loc[feb_last].equals(weights.loc[feb_last])


def test_weekly_rebalance_remains_available_as_sensitivity_policy() -> None:
    weights = _daily_weights()
    out = rebalance_weekly(weights)

    first_friday = pd.Timestamp("2024-01-05")
    next_monday = pd.Timestamp("2024-01-08")

    assert out.index.equals(weights.index)
    assert out.loc[first_friday].equals(weights.loc[first_friday])
    assert out.loc[next_monday].equals(weights.loc[first_friday])


def test_signal_threshold_rebalance_updates_only_on_large_weight_change() -> None:
    idx = pd.bdate_range("2024-01-02", periods=5)
    target = pd.DataFrame(
        {
            "SPY US Equity": [0.50, 0.54, 0.56, 0.70, 0.71],
            "IEF US Equity": [0.50, 0.46, 0.44, 0.30, 0.29],
        },
        index=idx,
    )

    out = rebalance_signal_threshold(target, threshold=0.10)

    assert out.iloc[0].equals(target.iloc[0])
    assert out.iloc[1].equals(target.iloc[0])
    assert out.iloc[2].equals(target.iloc[0])
    assert out.iloc[3].equals(target.iloc[3])
    assert out.iloc[4].equals(target.iloc[3])
