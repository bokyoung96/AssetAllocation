from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from root import TFT_ARTIFACTS_DIR


@dataclass(frozen=True)
class ViewPaths:
    run_name: str
    out_root: Path
    interpret_dir: Path
    report_dir: Path
    report_all_path: Path
    past_mean_path: Path

    @staticmethod
    def from_score_path(score_path: Path) -> "ViewPaths":
        score = Path(score_path).resolve()
        run_name = score.parent.name
        out_root = TFT_ARTIFACTS_DIR / "out" / run_name
        interpret_dir = out_root / "interpret"
        report_dir = out_root / "report"
        return ViewPaths(
            run_name=run_name,
            out_root=out_root,
            interpret_dir=interpret_dir,
            report_dir=report_dir,
            report_all_path=report_dir / "dir_all.parquet",
            past_mean_path=interpret_dir / "past_vsn_mean.parquet",
        )


class InterpretationView:
    def __init__(self, paths: ViewPaths):
        self.paths = paths

    @property
    def is_ready(self) -> bool:
        return self.paths.interpret_dir.exists()

    def _read(self, name: str) -> pd.DataFrame | None:
        path = self.paths.interpret_dir / name
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def _read_by_date(self, name: str) -> pd.DataFrame | None:
        df = self._read(name)
        if df is None:
            return None
        if "date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index("date")
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        return df.sort_index()

    @staticmethod
    def _to_month(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        return df.resample("ME").mean().dropna(how="all")

    @staticmethod
    def _to_year(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        return df.resample("YE").mean().dropna(how="all")

    @staticmethod
    def _plot_bar(ax, df: pd.DataFrame, *, x_col: str, y_col: str, title: str, top_k: int) -> None:
        use = df.sort_values(y_col, ascending=False).head(int(top_k)).iloc[::-1]
        ax.barh(use[x_col], use[y_col], color="#1E40AF", alpha=0.85)
        ax.set_title(title, fontsize=12, fontweight="normal", loc="left")
        ax.set_xlabel("Weight")
        ax.grid(True, axis="x", color="#D0D7DE", linewidth=0.8, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    @staticmethod
    def _heat(ax, df: pd.DataFrame, *, title: str, top_k: int, cmap: str, date_fmt: str) -> None:
        if df.empty:
            raise ValueError("Empty by-date frame.")
        top = df.mean(axis=0).sort_values(ascending=False).head(int(top_k)).index.tolist()
        data = df[top].T
        raw = data.to_numpy(dtype=float)
        row_mean = np.nanmean(raw, axis=1, keepdims=True)
        row_std = np.nanstd(raw, axis=1, keepdims=True)
        row_std = np.where(row_std < 1e-8, 1.0, row_std)
        arr = (raw - row_mean) / row_std
        arr = np.clip(arr, -2.5, 2.5)
        im = ax.imshow(arr, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-2.5, vmax=2.5)

        y = np.arange(len(top))
        ax.set_yticks(y)
        ax.set_yticklabels(top, fontsize=8)

        n = len(df.index)
        ticks = np.linspace(0, max(n - 1, 0), num=min(8, n), dtype=int) if n > 0 else np.array([], dtype=int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([df.index[i].strftime(date_fmt) for i in ticks], rotation=30, ha="right", fontsize=8)

        ax.set_title(title, fontsize=12, fontweight="normal", loc="left")
        ax.set_xlabel("Date")
        cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("relative level (z-score)", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def plot_mean(self, *, top_k: int = 12, figsize: tuple[int, int] = (15, 4)):
        past = self._read("past_vsn_mean.parquet")
        future = self._read("future_vsn_mean.parquet")
        attn = self._read("attention_mean.parquet")
        if past is None or future is None or attn is None:
            raise FileNotFoundError(f"Mean interpretation files are missing in: {self.paths.interpret_dir}")

        fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
        self._plot_bar(axes[0], past, x_col="feature", y_col="weight", title="Past Mean Weight", top_k=top_k)
        self._plot_bar(axes[1], future, x_col="feature", y_col="weight", title="Future Mean Weight", top_k=top_k)
        self._plot_bar(axes[2], attn, x_col="lag", y_col="weight", title="Attention Mean Weight", top_k=top_k)
        fig.suptitle(f"Interpretation Mean ({self.paths.run_name})", fontsize=13, x=0.02, ha="left")
        return fig, axes

    def plot_by_date(self, *, top_k: int = 10, figsize: tuple[int, int] = (14, 9)):
        past = self._read_by_date("past_vsn_by_date.parquet")
        future = self._read_by_date("future_vsn_by_date.parquet")
        attn = self._read_by_date("attention_by_date.parquet")
        if past is None or future is None or attn is None:
            raise FileNotFoundError(f"By-date interpretation files are missing in: {self.paths.interpret_dir}")

        fig, axes = plt.subplots(3, 1, figsize=figsize, constrained_layout=True)
        self._heat(axes[0], past, title="Past Weight by Date", top_k=top_k, cmap="RdBu_r", date_fmt="%Y-%m-%d")
        self._heat(axes[1], future, title="Future Weight by Date", top_k=top_k, cmap="RdBu_r", date_fmt="%Y-%m-%d")
        self._heat(axes[2], attn, title="Attention by Date", top_k=top_k, cmap="RdBu_r", date_fmt="%Y-%m-%d")
        fig.suptitle(f"Interpretation by Date ({self.paths.run_name})", fontsize=13, x=0.02, ha="left")
        return fig, axes

    def plot_by_month(self, *, top_k: int = 10, figsize: tuple[int, int] = (14, 9)):
        past = self._read_by_date("past_vsn_by_date.parquet")
        future = self._read_by_date("future_vsn_by_date.parquet")
        attn = self._read_by_date("attention_by_date.parquet")
        if past is None or future is None or attn is None:
            raise FileNotFoundError(f"By-date interpretation files are missing in: {self.paths.interpret_dir}")

        past_m = self._to_month(past)
        future_m = self._to_month(future)
        attn_m = self._to_month(attn)

        fig, axes = plt.subplots(3, 1, figsize=figsize, constrained_layout=True)
        self._heat(axes[0], past_m, title="Past Weight by Month", top_k=top_k, cmap="RdBu_r", date_fmt="%Y-%m")
        self._heat(axes[1], future_m, title="Future Weight by Month", top_k=top_k, cmap="RdBu_r", date_fmt="%Y-%m")
        self._heat(axes[2], attn_m, title="Attention by Month", top_k=top_k, cmap="RdBu_r", date_fmt="%Y-%m")
        fig.suptitle(f"Interpretation by Month ({self.paths.run_name})", fontsize=13, x=0.02, ha="left")
        return fig, axes

    def plot_by_year(self, *, top_k: int = 10, figsize: tuple[int, int] = (14, 9)):
        past = self._read_by_date("past_vsn_by_date.parquet")
        future = self._read_by_date("future_vsn_by_date.parquet")
        attn = self._read_by_date("attention_by_date.parquet")
        if past is None or future is None or attn is None:
            raise FileNotFoundError(f"By-date interpretation files are missing in: {self.paths.interpret_dir}")

        past_y = self._to_year(past)
        future_y = self._to_year(future)
        attn_y = self._to_year(attn)

        fig, axes = plt.subplots(3, 1, figsize=figsize, constrained_layout=True)
        self._heat(axes[0], past_y, title="Past Weight by Year", top_k=top_k, cmap="RdBu_r", date_fmt="%Y")
        self._heat(axes[1], future_y, title="Future Weight by Year", top_k=top_k, cmap="RdBu_r", date_fmt="%Y")
        self._heat(axes[2], attn_y, title="Attention by Year", top_k=top_k, cmap="RdBu_r", date_fmt="%Y")
        fig.suptitle(f"Interpretation by Year ({self.paths.run_name})", fontsize=13, x=0.02, ha="left")
        return fig, axes

    def plot_all(self) -> list[tuple]:
        if not self.is_ready:
            return []
        figures: list[tuple] = []
        for draw in (self.plot_mean, self.plot_by_year, self.plot_by_month, self.plot_by_date):
            try:
                figures.append(draw())
            except Exception:
                continue
        return figures


class DirectionView:
    def __init__(self, paths: ViewPaths):
        self.paths = paths

    @property
    def is_ready(self) -> bool:
        return self.paths.report_all_path.exists()

    @property
    def is_past_ready(self) -> bool:
        return self.paths.past_mean_path.exists()

    def _read(self) -> pd.DataFrame:
        if not self.paths.report_all_path.exists():
            raise FileNotFoundError(f"Missing report file: {self.paths.report_all_path}")
        return pd.read_parquet(self.paths.report_all_path)

    def _read_past(self) -> pd.DataFrame:
        if not self.paths.past_mean_path.exists():
            raise FileNotFoundError(f"Missing past interpretation file: {self.paths.past_mean_path}")
        return pd.read_parquet(self.paths.past_mean_path)

    @staticmethod
    def _group(name: str) -> str:
        key = str(name)
        if key.startswith("kp_"):
            return "known_past"
        if key.startswith("kf_"):
            return "known_future"
        return "observed"

    @staticmethod
    def _bar_signed(ax, df: pd.DataFrame, *, x: str, y: str, title: str) -> None:
        colors = np.where(df[x].to_numpy(dtype=float) >= 0.0, "#1E40AF", "#E53935")
        ax.barh(df[y], df[x], color=colors, alpha=0.9)
        ax.axvline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
        ax.grid(True, axis="x", color="#D0D7DE", linewidth=0.8, alpha=0.6)
        ax.set_title(title, fontsize=12, loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    @staticmethod
    def _past_to_feature(name: str) -> str:
        key = str(name)
        if key.startswith("known_"):
            return f"kp_{key[len('known_'):]}"
        return key

    def _merge_past_relation(self) -> pd.DataFrame:
        relation = self._read().copy()
        past = self._read_past().copy()
        if "feature" not in past.columns or "weight" not in past.columns:
            raise ValueError(f"Unexpected past_vsn_mean schema in: {self.paths.past_mean_path}")

        use = past.rename(columns={"feature": "past_feature", "weight": "past_weight"})
        use["feature"] = use["past_feature"].map(self._past_to_feature)
        merged = use.merge(relation, on="feature", how="left", validate="one_to_one")
        merged = merged.dropna(subset=["rel_corr"]).copy()
        if merged.empty:
            raise ValueError("No overlapping features between past_vsn_mean and relation report.")
        return merged

    @staticmethod
    def _select_label_rows(df: pd.DataFrame, *, annotate_k: int | None) -> pd.DataFrame:
        k = len(df) if annotate_k is None else max(int(annotate_k), 0)
        k = min(k, len(df))
        if k == 0 or df.empty:
            return df.head(0)
        if k >= len(df):
            out = df.copy()
            out["label_score"] = out["past_weight"].rank(pct=True) * 0.4 + out["rel_abs"].rank(pct=True) * 0.6
            return out.sort_values("label_score", ascending=False)

        k_past = max(1, k // 3)
        k_hi = max(1, (k - k_past) // 2)
        k_lo = max(1, k - k_past - k_hi)

        by_past = df.nlargest(k_past, "past_weight")
        by_hi = df.nlargest(k_hi, "rel_corr")
        by_lo = df.nsmallest(k_lo, "rel_corr")
        chosen = pd.concat([by_past, by_hi, by_lo], axis=0).drop_duplicates(subset=["feature"]).copy()

        if len(chosen) < k:
            rest = df.loc[~df["feature"].isin(chosen["feature"])]
            if not rest.empty:
                extra = rest.nlargest(k - len(chosen), "rel_abs")
                chosen = pd.concat([chosen, extra], axis=0)

        chosen["label_score"] = chosen["past_weight"].rank(pct=True) * 0.4 + chosen["rel_abs"].rank(pct=True) * 0.6
        return chosen.sort_values("label_score", ascending=False).head(k)

    @staticmethod
    def _annotate_scatter_side_labels(
        ax,
        rows: pd.DataFrame,
        *,
        x_col: str,
        y_col: str,
        text_col: str,
        color_col: str = "rel_corr",
        fontsize: int = 8,
    ) -> None:
        if rows.empty:
            return

        # Keep labels close to points and avoid overlap without leader lines.
        offsets = [
            (8, 8),
            (8, -10),
            (-8, 8),
            (-8, -10),
            (12, 0),
            (-12, 0),
            (0, 12),
            (0, -12),
            (14, 10),
            (14, -12),
            (-14, 10),
            (-14, -12),
            (18, 4),
            (18, -6),
            (-18, 4),
            (-18, -6),
        ]
        placed: list[tuple[float, float, float, float]] = []

        def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
            return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])

        # Prioritize extreme rel_corr first, then high past_weight.
        part = rows.copy()
        part["priority"] = part["rel_abs"].rank(ascending=False, method="first") + part["past_weight"].rank(
            ascending=False, method="first"
        )
        part = part.sort_values("priority", ascending=True)

        x0, y0, x1, y1 = ax.bbox.x0, ax.bbox.y0, ax.bbox.x1, ax.bbox.y1
        for _, row in part.iterrows():
            x = float(row[x_col])
            y = float(row[y_col])
            label = str(row[text_col])
            px, py = ax.transData.transform((x, y))
            base_font = fontsize if len(part) <= 14 else max(7, fontsize - 1)
            width = max(36.0, 5.1 * len(label))
            height = 10.5
            txt_color = "#1E40AF" if float(row.get(color_col, 0.0)) >= 0.0 else "#B91C1C"

            placed_here = False
            for font_size in (base_font, max(6, base_font - 1)):
                for ox, oy in offsets:
                    rect = (px + ox - 1.0, py + oy - 1.0, px + ox + width, py + oy + height)
                    inside = rect[0] >= x0 and rect[2] <= x1 and rect[1] >= y0 and rect[3] <= y1
                    if not inside:
                        continue
                    if any(_overlap(rect, prev) for prev in placed):
                        continue
                    ax.annotate(
                        label,
                        (x, y),
                        fontsize=font_size,
                        color=txt_color,
                        xytext=(ox, oy),
                        textcoords="offset points",
                        annotation_clip=True,
                        clip_on=True,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
                    )
                    placed.append(rect)
                    placed_here = True
                    break
                if placed_here:
                    break

            # Skip label if no non-overlapping slot is available.
            if not placed_here:
                continue

    @staticmethod
    def _add_figure_caption(fig: plt.Figure, text: str, *, y: float = 0.03) -> None:
        fig.text(
            0.02,
            y,
            text,
            fontsize=9,
            color="#374151",
            ha="left",
            va="bottom",
        )

    @staticmethod
    def _annotate_non_overlapping(
        ax,
        rows: pd.DataFrame,
        *,
        x_col: str,
        y_col: str,
        text_col: str,
        fontsize: int = 8,
    ) -> None:
        if rows.empty:
            return

        offsets = [(6, 6), (6, -10), (-8, 8), (-8, -10), (10, 0), (-12, 0), (0, 12), (0, -12), (14, 8), (-14, 8)]
        placed: list[tuple[float, float, float, float]] = []

        def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
            return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])

        x0, y0, x1, y1 = ax.bbox.x0, ax.bbox.y0, ax.bbox.x1, ax.bbox.y1

        for _, row in rows.iterrows():
            x = float(row[x_col])
            y = float(row[y_col])
            label = str(row[text_col])
            px, py = ax.transData.transform((x, y))
            width = max(42.0, 5.6 * len(label))
            height = 12.0

            placed_here = False
            for ox, oy in offsets:
                rect = (px + ox - 1.0, py + oy - 1.0, px + ox + width, py + oy + height)
                inside = rect[0] >= x0 and rect[2] <= x1 and rect[1] >= y0 and rect[3] <= y1
                if not inside:
                    continue
                if any(_overlap(rect, prev) for prev in placed):
                    continue
                ax.annotate(
                    label,
                    (x, y),
                    fontsize=fontsize,
                    xytext=(ox, oy),
                    textcoords="offset points",
                    annotation_clip=True,
                    clip_on=True,
                    bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.82},
                )
                placed.append(rect)
                placed_here = True
                break

            if not placed_here:
                ox, oy = offsets[0]
                ax.annotate(
                    label,
                    (x, y),
                    fontsize=fontsize,
                    xytext=(ox, oy),
                    textcoords="offset points",
                    annotation_clip=True,
                    clip_on=True,
                    bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.82},
                )

    def plot_summary(self, *, top_k: int = 15, figsize: tuple[int, int] = (14, 10)):
        data = self._read().copy()
        use_pert = bool(data.get("pert_n", pd.Series([0])).max() > 0)

        fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=False)
        rel = data.sort_values("rel_abs", ascending=False).head(int(top_k)).sort_values("rel_corr", ascending=True)
        self._bar_signed(axes[0, 0], rel, x="rel_corr", y="feature", title="Top Relation (signed corr)")
        axes[0, 0].set_xlabel("corr(feature, p_up)")

        if use_pert:
            pert = data.sort_values("pert_abs", ascending=False).head(int(top_k)).sort_values("pert_eff", ascending=True)
            self._bar_signed(axes[0, 1], pert, x="pert_eff", y="feature", title="Top Perturbation Effect")
            axes[0, 1].set_xlabel("delta p_up (feature +/-)")
        else:
            axes[0, 1].text(0.5, 0.5, "perturbation disabled\n(report_opt=rel)", ha="center", va="center", fontsize=11)
            axes[0, 1].set_axis_off()

        if use_pert:
            same = data.get("same_dir", pd.Series([pd.NA] * len(data))).fillna(False).astype(bool)
            colors = np.where(same.to_numpy(), "#1E40AF", "#E53935")
            axes[1, 0].scatter(data["rel_corr"], data["pert_eff"], c=colors, s=24, alpha=0.85)
            axes[1, 0].axvline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
            axes[1, 0].axhline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
            axes[1, 0].grid(True, color="#D0D7DE", linewidth=0.8, alpha=0.6)
            axes[1, 0].set_title("Direction Consistency", fontsize=12, loc="left")
            axes[1, 0].set_xlabel("relation corr")
            axes[1, 0].set_ylabel("perturb effect")
            idx = (data["rel_abs"] + data["pert_abs"]).sort_values(ascending=False).head(8).index
            points = data.loc[idx, ["feature", "rel_corr", "pert_eff"]].rename(columns={"feature": "label"})
            self._annotate_non_overlapping(
                axes[1, 0],
                points,
                x_col="rel_corr",
                y_col="pert_eff",
                text_col="label",
                fontsize=8,
            )
        else:
            grp_rel = data.assign(group=data["feature"].map(self._group)).groupby("group", as_index=False)["rel_abs"].mean()
            axes[1, 0].bar(grp_rel["group"], grp_rel["rel_abs"], color="#1E40AF", alpha=0.9)
            axes[1, 0].grid(True, axis="y", color="#D0D7DE", linewidth=0.8, alpha=0.6)
            axes[1, 0].set_title("Mean |Relation| by Group", fontsize=12, loc="left")
            axes[1, 0].set_ylabel("mean abs corr")

        grp = data.assign(group=data["feature"].map(self._group)).groupby("group", as_index=False).agg(
            rel_abs=("rel_abs", "mean"),
            pert_abs=("pert_abs", "mean"),
        )
        x = np.arange(len(grp))
        w = 0.35
        axes[1, 1].bar(x - w / 2, grp["rel_abs"], width=w, color="#1E40AF", alpha=0.9, label="relation")
        axes[1, 1].bar(x + w / 2, grp["pert_abs"], width=w, color="#E53935", alpha=0.9, label="perturbation")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(grp["group"])
        axes[1, 1].grid(True, axis="y", color="#D0D7DE", linewidth=0.8, alpha=0.6)
        axes[1, 1].set_title("Mean Abs Effect by Group", fontsize=12, loc="left")
        axes[1, 1].legend(frameon=False, fontsize=9)

        for ax in axes.ravel():
            if ax.axison:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

        fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.12, hspace=0.35, wspace=0.25)
        fig.suptitle(f"Direction Report ({self.paths.run_name})", fontsize=13, x=0.02, ha="left", y=0.975)
        self._add_figure_caption(
            fig,
            "Relation: how feature values move with p_up (corr/slope).  "
            "Perturbation: how much p_up changes when the feature is nudged +/-.",
            y=0.03,
        )
        return fig, axes

    def plot_realized_return_corr(self, *, top_k: int = 15, figsize: tuple[int, int] = (15, 6)):
        data = self._read().copy()
        needed = {"ret20_corr", "ret20_abs", "rel_corr", "rel_abs"}
        if not needed.issubset(data.columns):
            fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
            ax.axis("off")
            ax.text(0.5, 0.5, "realized return correlation columns are missing", ha="center", va="center", fontsize=11)
            fig.suptitle(f"Realized Return Correlation ({self.paths.run_name})", fontsize=13, x=0.02, ha="left")
            return fig, np.array([ax])

        use = data.dropna(subset=["ret20_corr"]).copy()
        if use.empty:
            fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
            ax.axis("off")
            ax.text(0.5, 0.5, "no realized return correlation data", ha="center", va="center", fontsize=11)
            fig.suptitle(f"Realized Return Correlation ({self.paths.run_name})", fontsize=13, x=0.02, ha="left")
            return fig, np.array([ax])

        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=False)
        top = use.sort_values("ret20_abs", ascending=False).head(int(top_k)).sort_values("ret20_corr", ascending=True)
        self._bar_signed(axes[0], top, x="ret20_corr", y="feature", title="Top Relation with Realized Return")
        axes[0].set_xlabel("corr(feature, forward return)")

        colors = np.where(use["ret20_corr"].to_numpy(dtype=float) >= 0.0, "#1E40AF", "#E53935")
        axes[1].scatter(use["rel_corr"], use["ret20_corr"], c=colors, s=30, alpha=0.78)
        axes[1].axvline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
        axes[1].axhline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
        axes[1].grid(True, color="#D0D7DE", linewidth=0.8, alpha=0.6)
        axes[1].set_title("Model Relation versus Realized Return", fontsize=12, loc="left")
        axes[1].set_xlabel("corr(feature, p_up)")
        axes[1].set_ylabel("corr(feature, forward return)")

        idx = (use["ret20_abs"] + use["rel_abs"]).sort_values(ascending=False).head(10).index
        lab = use.loc[idx, ["feature", "rel_corr", "ret20_corr"]].rename(columns={"feature": "label"})
        self._annotate_non_overlapping(
            axes[1],
            lab,
            x_col="rel_corr",
            y_col="ret20_corr",
            text_col="label",
            fontsize=8,
        )

        axes[1].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)

        fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.20, wspace=0.25)
        fig.suptitle(f"Realized Return Correlation ({self.paths.run_name})", fontsize=13, x=0.02, ha="left", y=0.96)
        self._add_figure_caption(
            fig,
            "Left: top feature correlations with realized forward return.  "
            "Right: feature-level relation to p_up versus realized-return correlation.",
            y=0.05,
        )
        return fig, axes

    def plot_past_vs_relation(
        self,
        *,
        top_k_past: int = 15,
        top_k_rel: int = 15,
        annotate_k: int | None = None,
        figsize: tuple[int, int] = (15, 6),
    ):
        data = self._merge_past_relation()
        top_past = set(data.sort_values("past_weight", ascending=False).head(int(top_k_past))["feature"])
        top_rel = set(data.sort_values("rel_abs", ascending=False).head(int(top_k_rel))["feature"])
        focus = top_past | top_rel
        data["is_focus"] = data["feature"].isin(focus)

        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=False)
        colors_all = np.where(data["rel_corr"].to_numpy(dtype=float) >= 0.0, "#1E40AF", "#E53935")
        axes[0].scatter(data["past_weight"], data["rel_corr"], c=colors_all, s=30, alpha=0.55)
        focus_df = data[data["is_focus"]]
        colors_focus = np.where(focus_df["rel_corr"].to_numpy(dtype=float) >= 0.0, "#1E40AF", "#E53935")
        axes[0].scatter(
            focus_df["past_weight"],
            focus_df["rel_corr"],
            c=colors_focus,
            s=70,
            alpha=0.95,
            edgecolors="#111827",
            linewidths=0.6,
        )
        axes[0].axhline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
        axes[0].grid(True, color="#D0D7DE", linewidth=0.8, alpha=0.6)
        axes[0].set_xlabel("past weight (VSN)")
        axes[0].set_ylabel("rel_corr")
        axes[0].set_title("Past versus Relation Corr", fontsize=12, loc="left")
        axes[0].spines["top"].set_visible(False)
        axes[0].spines["right"].set_visible(False)

        labels = self._select_label_rows(focus_df, annotate_k=annotate_k).copy().rename(columns={"past_feature": "label"})
        self._annotate_scatter_side_labels(
            axes[0],
            labels,
            x_col="past_weight",
            y_col="rel_corr",
            text_col="label",
            fontsize=8,
        )

        focus_sorted = focus_df.sort_values("past_weight", ascending=False).copy()
        y = np.arange(len(focus_sorted))
        colors_rel = np.where(focus_sorted["rel_corr"].to_numpy(dtype=float) >= 0.0, "#1E40AF", "#E53935")
        axes[1].barh(y, focus_sorted["rel_corr"], color=colors_rel, alpha=0.9)
        axes[1].axvline(0.0, color="#9CA3AF", linewidth=0.9, alpha=0.8)
        axes[1].grid(True, axis="x", color="#D0D7DE", linewidth=0.8, alpha=0.6)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(focus_sorted["past_feature"])
        axes[1].invert_yaxis()
        axes[1].set_xlabel("rel_corr (bar)")
        axes[1].set_title("Focus Features: rel_corr and past weight", fontsize=12, loc="left")
        axes[1].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)

        ax2 = axes[1].twiny()
        ax2.scatter(focus_sorted["past_weight"], y, color="#111827", s=28, alpha=0.9)
        ax2.set_xlabel("past weight (dot)")
        ax2.grid(False)
        ax2.spines["bottom"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_visible(False)

        legend_handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#1E40AF", markeredgecolor="#1E40AF", markersize=7, label="rel_corr >= 0"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#E53935", markeredgecolor="#E53935", markersize=7, label="rel_corr < 0"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#9CA3AF", markeredgecolor="#111827", markersize=7, label="focus(top past/top relation)"),
        ]
        fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.24, wspace=0.28)
        fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.12), ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"Past versus Relation ({self.paths.run_name})", fontsize=13, x=0.02, ha="left", y=0.965)
        self._add_figure_caption(
            fig,
            "Left: each point is a feature (x=past weight, y=rel_corr).  "
            "Labels include top past-weight and both high/low rel_corr features.  "
            "Right: same focus features with rel_corr bars and past-weight dots.",
            y=0.03,
        )
        return fig, axes


class View:
    def __init__(self, paths: ViewPaths):
        self.paths = paths
        self.interpretation = InterpretationView(paths)
        self.direction = DirectionView(paths)

    @staticmethod
    def from_score_path(score_path: Path) -> "View":
        return View(ViewPaths.from_score_path(score_path))
