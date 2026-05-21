from __future__ import annotations

import numpy as np
import pandas as pd

from SP500.preprocess.features import Feature, FeatureCatalog, FeatureSpec, add_feature


class _Ops:
    @staticmethod
    def safe_div(num, denom):
        out = num.divide(denom)
        return out.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def ema(x, span: int):
        return x.ewm(span=span, adjust=False).mean()

    @staticmethod
    def zscore(x, window: int, *, clip: float | None = 5.0):
        mean = x.rolling(window, min_periods=5).mean()
        std = x.rolling(window, min_periods=5).std()
        out = (x - mean) / std
        out = out.replace([np.inf, -np.inf], np.nan)
        if clip is not None:
            out = out.clip(-clip, clip)
        return out

    @staticmethod
    def rolling_cap(x, *, window: int = 252, q: float = 0.99, min_periods: int | None = None):
        mp = window if min_periods is None else min_periods
        cap = x.rolling(window=window, min_periods=mp).quantile(q)
        return x.clip(upper=cap)

    @staticmethod
    def trading_value(df: pd.DataFrame):
        vwap = df.get(("vwap"))
        price = vwap.fillna(df[("close")]) if vwap is not None else df[("close")]
        return price * df[("vol")]


class TURNOVER(Feature):
    def run(self, df):
        trading_value = _Ops.trading_value(df)
        turnover = _Ops.safe_div(trading_value, df[("mcap")] * 1e6)
        capped = _Ops.rolling_cap(turnover, window=252, q=0.99, min_periods=60)
        return add_feature(df, "turnover", capped)


class RET1(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(1, fill_method=None)
        return add_feature(df, "ret1", ret)


class RET5(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(5, fill_method=None)
        return add_feature(df, "ret5", ret)


class RET10(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(10, fill_method=None)
        return add_feature(df, "ret10", ret)


class M1(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(21, fill_method=None)
        return add_feature(df, "m1", ret)


class M3(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(63, fill_method=None)
        return add_feature(df, "m3", ret)


class M6(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(126, fill_method=None)
        return add_feature(df, "m6", ret)


class M12(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(252, fill_method=None)
        return add_feature(df, "m12", ret)


class M1_VA(Feature):
    def run(self, df):
        m1 = df[("close")].pct_change(21, fill_method=None)
        vol20 = df[("close")].pct_change(fill_method=None).rolling(20).std()
        return add_feature(df, "m1_va", _Ops.safe_div(m1, vol20))


class M12_VA(Feature):
    def run(self, df):
        m12 = df[("close")].pct_change(252, fill_method=None)
        vol20 = df[("close")].pct_change(fill_method=None).rolling(20).std()
        return add_feature(df, "m12_va", _Ops.safe_div(m12, vol20))


class REV5(Feature):
    def run(self, df):
        ret = -df[("close")].pct_change(5, fill_method=None)
        return add_feature(df, "rev5", ret)


class VOL5(Feature):
    def run(self, df):
        vol = df[("close")].pct_change(fill_method=None).rolling(5).std()
        return add_feature(df, "vol5", vol)


class VOL10(Feature):
    def run(self, df):
        vol = df[("close")].pct_change(fill_method=None).rolling(10).std()
        return add_feature(df, "vol10", vol)


class VOL20(Feature):
    def run(self, df):
        vol = df[("close")].pct_change(fill_method=None).rolling(20).std()
        return add_feature(df, "vol20", vol)


class VOL60(Feature):
    def run(self, df):
        vol = df[("close")].pct_change(fill_method=None).rolling(60).std()
        return add_feature(df, "vol60", vol)


class VOL120(Feature):
    def run(self, df):
        vol = df[("close")].pct_change(fill_method=None).rolling(120).std()
        return add_feature(df, "vol120", vol)


class HLR(Feature):
    def run(self, df):
        hlr = _Ops.safe_div(df[("high")] - df[("low")], df[("close")])
        return add_feature(df, "hlr", hlr)


class IDV(Feature):
    def run(self, df):
        idv = _Ops.safe_div(df[("high")] - df[("low")], df[("open")])
        return add_feature(df, "idv", idv)


class TRANGE(Feature):
    def run(self, df):
        prev_close = df[("close")].shift(1)
        range1 = df[("high")] - df[("low")]
        range2 = (df[("high")] - prev_close).abs()
        range3 = (df[("low")] - prev_close).abs()
        tr = np.maximum(range1, np.maximum(range2, range3))
        tr_norm = _Ops.safe_div(tr, df[("close")])
        return add_feature(df, "trange", tr_norm)


class VOLZ(Feature):
    def run(self, df):
        volz = _Ops.zscore(df[("vol")], 20)
        return add_feature(df, "volz", volz)


class VOLMA20(Feature):
    def run(self, df):
        volma = df[("vol")].rolling(20).mean()
        volma = np.log1p(volma)
        return add_feature(df, "volma20", volma)


class VOLMA_R(Feature):
    def run(self, df):
        volma20 = df[("vol")].rolling(20).mean()
        volr = _Ops.safe_div(df[("vol")], volma20)
        return add_feature(df, "volma_r", volr)


class AMIHUD(Feature):
    def run(self, df):
        ret = df[("close")].pct_change(fill_method=None)
        trading_value = _Ops.trading_value(df)
        amihud = _Ops.safe_div(ret.abs() * 1e6, trading_value)
        capped = _Ops.rolling_cap(amihud, window=252, q=0.99, min_periods=60)
        return add_feature(df, "amihud", capped)


class SPRD(Feature):
    def run(self, df):
        sprd = _Ops.safe_div(df[("high")] - df[("low")], df[("close")])
        sprd = sprd.abs()
        return add_feature(df, "sprd", sprd)


class PIMPACT(Feature):
    def run(self, df):
        prev_close = df[("close")].shift(1)
        range1 = df[("high")] - df[("low")]
        range2 = (df[("high")] - prev_close).abs()
        range3 = (df[("low")] - prev_close).abs()
        tr = np.maximum(range1, np.maximum(range2, range3))
        trading_value = _Ops.trading_value(df)
        pimpact = _Ops.safe_div(tr * 1e6, trading_value)
        capped = _Ops.rolling_cap(pimpact, window=252, q=0.99, min_periods=60)
        return add_feature(df, "pimpact", capped)


class VOLSHOCK(Feature):
    def run(self, df):
        volma20 = df[("vol")].rolling(20).mean()
        volstd20 = df[("vol")].rolling(20).std()
        volshock = _Ops.safe_div(df[("vol")] - volma20, volstd20)
        return add_feature(df, "volshock", volshock.clip(-5, 5))


class MA5(Feature):
    def run(self, df):
        ma = df[("close")].rolling(5).mean()
        dist = _Ops.safe_div(df[("close")], ma) - 1
        return add_feature(df, "ma5", dist)


class MA20(Feature):
    def run(self, df):
        ma = df[("close")].rolling(20).mean()
        dist = _Ops.safe_div(df[("close")], ma) - 1
        return add_feature(df, "ma20", dist)


class MA60(Feature):
    def run(self, df):
        ma = df[("close")].rolling(60).mean()
        dist = _Ops.safe_div(df[("close")], ma) - 1
        return add_feature(df, "ma60", dist)


class MA120(Feature):
    def run(self, df):
        ma = df[("close")].rolling(120).mean()
        dist = _Ops.safe_div(df[("close")], ma) - 1
        return add_feature(df, "ma120", dist)


class MACD(Feature):
    def run(self, df):
        ema12 = _Ops.ema(df[("close")], 12)
        ema26 = _Ops.ema(df[("close")], 26)
        macd = ema12 - ema26
        macd_ratio = _Ops.safe_div(macd, df[("close")])
        return add_feature(df, "macd", macd_ratio)


class MACDS(Feature):
    def run(self, df):
        ema12 = _Ops.ema(df[("close")], 12)
        ema26 = _Ops.ema(df[("close")], 26)
        macd = ema12 - ema26
        macd_ratio = _Ops.safe_div(macd, df[("close")])
        macds = _Ops.ema(macd_ratio, 9)
        return add_feature(df, "macds", macds)


class RSI14(Feature):
    def run(self, df):
        delta = df[("close")].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
        rs = _Ops.safe_div(avg_gain, avg_loss)
        rsi = (100 - (100 / (1 + rs))) / 100.0
        return add_feature(df, "rsi14", rsi)


class STO_K(Feature):
    def run(self, df):
        low_k = df[("low")].rolling(14).min()
        high_k = df[("high")].rolling(14).max()
        sto_k = _Ops.safe_div(df[("close")] - low_k, (high_k - low_k))
        return add_feature(df, "sto_k", sto_k)


class STO_D(Feature):
    def run(self, df):
        low_k = df[("low")].rolling(14).min()
        high_k = df[("high")].rolling(14).max()
        sto_k = _Ops.safe_div(df[("close")] - low_k, (high_k - low_k))
        sto_d = sto_k.rolling(3).mean()
        return add_feature(df, "sto_d", sto_d)


class BOLL_UP(Feature):
    def run(self, df):
        mean = df[("close")].rolling(20).mean()
        std = df[("close")].rolling(20).std()
        boll_up = mean + 2 * std
        up_dist = _Ops.safe_div(boll_up - df[("close")], df[("close")])
        return add_feature(df, "boll_up", up_dist)


class BOLL_LOW(Feature):
    def run(self, df):
        mean = df[("close")].rolling(20).mean()
        std = df[("close")].rolling(20).std()
        boll_low = mean - 2 * std
        low_dist = _Ops.safe_div(df[("close")] - boll_low, df[("close")])
        return add_feature(df, "boll_low", low_dist)


class BOLL_W(Feature):
    def run(self, df):
        mean = df[("close")].rolling(20).mean()
        std = df[("close")].rolling(20).std()
        upper = mean + 2 * std
        lower = mean - 2 * std
        bw = _Ops.safe_div((upper - lower), mean)
        return add_feature(df, "boll_w", bw)


class BOLL_PCT(Feature):
    def run(self, df):
        mean = df[("close")].rolling(20).mean()
        std = df[("close")].rolling(20).std()
        upper = mean + 2 * std
        lower = mean - 2 * std
        pct = _Ops.safe_div(df[("close")] - lower, upper - lower)
        pct = pct.clip(0, 1)
        return add_feature(df, "boll_pct", pct)


class HIGH52(Feature):
    def run(self, df):
        high52 = _Ops.safe_div(df[("close")], df[("close")].rolling(252).max())
        return add_feature(df, "high52", high52)


class LOW52(Feature):
    def run(self, df):
        low52 = _Ops.safe_div(df[("close")], df[("close")].rolling(252).min())
        return add_feature(df, "low52", low52)


class PRICE_Z(Feature):
    def run(self, df):
        pz = _Ops.zscore(np.log(df[("close")]), 252)
        return add_feature(df, "price_z", pz)


class DIST_MA20(Feature):
    def run(self, df):
        ma20 = df[("close")].rolling(20).mean()
        dist = _Ops.safe_div(df[("close")], ma20) - 1
        return add_feature(df, "dist_ma20", dist)


class BREAKOUT(Feature):
    def run(self, df):
        rolling_max = df[("close")].rolling(20).max().shift(1)
        br = (df[("close")] > rolling_max).astype(int)
        return add_feature(df, "breakout", br)


RETURN_FEATURES = {
    "ret1",
    "ret5",
    "ret10",
    "m1",
    "m3",
    "m6",
    "m12",
    "m1_va",
    "m12_va",
    "rev5",
    "vol5",
    "vol10",
    "vol20",
    "vol60",
    "vol120",
    "amihud",
}


def _bm_excess_returns(close: pd.DataFrame, bm_ret: pd.Series) -> pd.DataFrame:
    bm_aligned = bm_ret.reindex(close.index)
    ret = close.pct_change(fill_method=None)
    return ret.sub(bm_aligned, axis=0)


def _ret_n(ret_adj: pd.DataFrame, n: int) -> pd.DataFrame:
    return (1 + ret_adj).rolling(n).apply(np.prod, raw=True) - 1


def build_bm_adjusted_features(
    df: pd.DataFrame,
    bm_ret: pd.Series,
    names: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    names_list = list(names)
    out = pd.DataFrame(index=df.index)

    need_ret = any(n in RETURN_FEATURES for n in names_list)
    ret_adj = _bm_excess_returns(df[("close")], bm_ret) if need_ret else None

    mapping = PRICE_CATALOG.mapping
    for name in names_list:
        if name in RETURN_FEATURES:
            if ret_adj is None:
                continue
            if name == "ret1":
                values = ret_adj
            elif name == "ret5":
                values = _ret_n(ret_adj, 5)
            elif name == "ret10":
                values = _ret_n(ret_adj, 10)
            elif name == "m1":
                values = _ret_n(ret_adj, 21)
            elif name == "m3":
                values = _ret_n(ret_adj, 63)
            elif name == "m6":
                values = _ret_n(ret_adj, 126)
            elif name == "m12":
                values = _ret_n(ret_adj, 252)
            elif name == "m1_va":
                m1 = _ret_n(ret_adj, 21)
                vol20 = ret_adj.rolling(20).std()
                values = _Ops.safe_div(m1, vol20)
            elif name == "m12_va":
                m12 = _ret_n(ret_adj, 252)
                vol20 = ret_adj.rolling(20).std()
                values = _Ops.safe_div(m12, vol20)
            elif name == "rev5":
                values = -_ret_n(ret_adj, 5)
            elif name == "vol5":
                values = ret_adj.rolling(5).std()
            elif name == "vol10":
                values = ret_adj.rolling(10).std()
            elif name == "vol20":
                values = ret_adj.rolling(20).std()
            elif name == "vol60":
                values = ret_adj.rolling(60).std()
            elif name == "vol120":
                values = ret_adj.rolling(120).std()
            elif name == "amihud":
                trading_value = _Ops.trading_value(df)
                amihud = _Ops.safe_div(ret_adj.abs() * 1e6, trading_value)
                values = _Ops.rolling_cap(amihud, window=252, q=0.99, min_periods=60)
            else:
                continue
            out = add_feature(out, name, values)
            continue

        feat_cls = mapping[name]
        feat = feat_cls()
        tmp = feat.run(df)
        cols = tmp.columns.get_level_values(0) == name
        out = pd.concat([out, tmp.loc[:, cols]], axis=1)

    return out


PRICE_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("ret1", RET1),
    FeatureSpec("ret5", RET5),
    FeatureSpec("ret10", RET10),
    FeatureSpec("m1", M1),
    FeatureSpec("m3", M3),
    FeatureSpec("m6", M6),
    FeatureSpec("m12", M12),
    FeatureSpec("m1_va", M1_VA),
    FeatureSpec("m12_va", M12_VA),
    FeatureSpec("rev5", REV5),
    FeatureSpec("vol5", VOL5),
    FeatureSpec("vol10", VOL10),
    FeatureSpec("vol20", VOL20),
    FeatureSpec("vol60", VOL60),
    FeatureSpec("vol120", VOL120),
    FeatureSpec("hlr", HLR),
    FeatureSpec("idv", IDV),
    FeatureSpec("trange", TRANGE),
    FeatureSpec("volz", VOLZ),
    FeatureSpec("volma20", VOLMA20),
    FeatureSpec("volma_r", VOLMA_R),
    FeatureSpec("amihud", AMIHUD),
    FeatureSpec("sprd", SPRD),
    FeatureSpec("pimpact", PIMPACT),
    FeatureSpec("turnover", TURNOVER),
    FeatureSpec("volshock", VOLSHOCK),
    FeatureSpec("ma5", MA5),
    FeatureSpec("ma20", MA20),
    FeatureSpec("ma60", MA60),
    FeatureSpec("ma120", MA120),
    FeatureSpec("macd", MACD),
    FeatureSpec("macds", MACDS),
    FeatureSpec("rsi14", RSI14),
    FeatureSpec("sto_k", STO_K),
    FeatureSpec("sto_d", STO_D),
    FeatureSpec("boll_up", BOLL_UP),
    FeatureSpec("boll_low", BOLL_LOW),
    FeatureSpec("boll_w", BOLL_W),
    FeatureSpec("boll_pct", BOLL_PCT),
    FeatureSpec("high52", HIGH52),
    FeatureSpec("low52", LOW52),
    FeatureSpec("price_z", PRICE_Z),
    FeatureSpec("dist_ma20", DIST_MA20),
    FeatureSpec("breakout", BREAKOUT),
)

PRICE_CATALOG = FeatureCatalog(PRICE_FEATURES)
DEFAULT_FEATURES = PRICE_CATALOG.names

