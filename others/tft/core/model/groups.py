from __future__ import annotations

BASE_PRICE_FEATURES = [
    "ret1",
    "ret5",
    "ret10",
    "price_z",
    "dist_ma20",
    "breakout",
    "ret1_cs_rank",
]

BM_FEATURES: list[str] = []

MOMENTUM_FEATURES = [
    "m1",
    "m3",
    "m6",
    "m12",
    "ma5",
    "ma20",
    "ma60",
    "ma120",
    "macd",
    "macds",
    "m1_cs_z",
]

VOLATILITY_FEATURES = [
    "vol5",
    "vol10",
    "vol20",
    "vol60",
    "vol120",
    "volz",
    "volma20",
    "volma_r",
    "trange",
    "idv",
    "volshock",
    "vol20_cs_z",
]

LIQUIDITY_FEATURES = [
    "turnover",
    "amihud",
    "sprd",
    "pimpact",
]

TECHNICAL_FEATURES = [
    "rsi14",
    "sto_k",
    "sto_d",
    "boll_up",
    "boll_low",
    "boll_w",
    "high52",
    "low52",
    "hlr",
]


def price_features(use_bm: bool = False) -> list[str]:
    feats = list(BASE_PRICE_FEATURES)
    if use_bm:
        feats.extend(BM_FEATURES)
    return feats


def group_lists(use_bm: bool = False) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    return (
        price_features(use_bm),
        MOMENTUM_FEATURES,
        VOLATILITY_FEATURES,
        LIQUIDITY_FEATURES,
        TECHNICAL_FEATURES,
    )


def feature_order(use_bm: bool = False) -> tuple[str, ...]:
    p, m, v, l, t = group_lists(use_bm)
    return tuple(p + m + v + l + t)
