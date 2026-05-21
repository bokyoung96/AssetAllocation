from __future__ import annotations

import ast
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PREPROCESS_DIR = Path(__file__).resolve().parent
SP500_DIR = PREPROCESS_DIR.parent
REPO_ROOT = SP500_DIR.parent
for cand in (REPO_ROOT, SP500_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from SP500.root import BM_PARQUET, DATA_DIR
from SP500.preprocess.pipeline import BasePipeline
from SP500.preprocess.tools import Tools


@dataclass(slots=True)
class BenchmarkPipeline(BasePipeline[pd.DataFrame]):
    ITEM_TO_FIELD = {
        "FG_PRICE_OPEN": "open",
        "FG_PRICE_HIGH": "high",
        "FG_PRICE_LOW": "low",
        "FG_PRICE": "close",
        "FG_TOTAL_RET_IDX": "tr",
    }
    FIELD_ORDER = ("open", "high", "low", "close", "tr")
    DEFAULT_SYMBOL = "SP50"
    DEFAULT_SYMBOLS = ("SP50", "SPXEKW")

    path: Path | None = None
    pattern: str = "Index_OLHCTV_*.csv"
    pq: Path = BM_PARQUET
    symbol: str | None = None
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    tools: Tools = field(default_factory=Tools)

    @staticmethod
    def resolve_latest(pattern: str, base: Path = DATA_DIR) -> Path:
        files = sorted(base.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No files match pattern {pattern} under {base}")
        return files[-1]

    def _resolve_path(self) -> Path:
        return self.path or self.resolve_latest(self.pattern, DATA_DIR)

    @staticmethod
    def _read_rows_csv(path: Path) -> list[list[str]]:
        errors = []
        for enc in ("utf-8-sig", "cp949", "utf-8"):
            try:
                with path.open(newline="", encoding=enc) as handle:
                    return [row for row in csv.reader(handle)]
            except UnicodeDecodeError as exc:
                errors.append(f"{enc}: {exc}")
        raise UnicodeDecodeError("utf-8", b"", 0, 1, " / ".join(errors))

    @classmethod
    def _read_rows(cls, path: Path) -> list[list[str]]:
        if path.suffix.lower() in {".xls", ".xlsx"}:
            df = pd.read_excel(path, header=None)
            rows = df.where(df.notna(), None).values.tolist()
        else:
            rows = cls._read_rows_csv(path)
        cleaned = []
        max_len = 0
        for row in rows:
            cleaned_row = []
            for cell in row:
                if cell is None:
                    cleaned_row.append("")
                elif isinstance(cell, float) and pd.isna(cell):
                    cleaned_row.append("")
                else:
                    cleaned_row.append(str(cell).strip())
            max_len = max(max_len, len(cleaned_row))
            cleaned.append(cleaned_row)
        if max_len == 0:
            return cleaned
        return [r + [""] * (max_len - len(r)) for r in cleaned]

    @staticmethod
    def _find_row(rows: list[list[str]], label: str) -> list[str]:
        for row in rows:
            if row and row[0] == label:
                return row
        raise ValueError(f"Row label not found: {label}")

    @staticmethod
    def _parse_date(value: str) -> pd.Timestamp | None:
        if value is None:
            return None
        val = str(value).strip()
        if not val:
            return None
        num = pd.to_numeric(val, errors="coerce")
        if not pd.isna(num):
            try:
                return pd.to_datetime(int(num), unit="D", origin="1899-12-30")
            except Exception:
                return None
        dt = pd.to_datetime(val, errors="coerce")
        if pd.isna(dt):
            return None
        return dt

    @staticmethod
    def _maybe_multiindex(df: pd.DataFrame) -> pd.DataFrame:
        parsed = []
        tuple_found = False
        for c in df.columns:
            if isinstance(c, tuple):
                parsed.append(c)
                tuple_found = True
                continue
            if isinstance(c, str) and c.startswith("(") and c.endswith(")"):
                try:
                    val = ast.literal_eval(c)
                    parsed.append(val)
                    tuple_found = tuple_found or isinstance(val, tuple)
                    continue
                except Exception:
                    pass
            parsed.append(c)
        if tuple_found:
            df = df.copy()
            df.columns = pd.MultiIndex.from_tuples(parsed)
        return df

    def _target_symbols(self) -> tuple[str, ...]:
        if self.symbol is not None and str(self.symbol).strip():
            return (str(self.symbol).strip(),)
        out = []
        for sym in self.symbols:
            s = str(sym).strip()
            if s and s not in out:
                out.append(s)
        if not out:
            raise ValueError("At least one benchmark symbol is required.")
        return tuple(out)

    def _field_columns(self, rows: list[list[str]], *, symbol: str) -> dict[str, int]:
        symbol_row = self._find_row(rows, "Symbol")
        item_row = self._find_row(rows, "Item Name")

        field_to_col: dict[str, int] = {}
        max_len = max(len(symbol_row), len(item_row))
        for idx in range(1, max_len):
            sym = symbol_row[idx] if idx < len(symbol_row) else ""
            item = item_row[idx] if idx < len(item_row) else ""
            if sym != symbol:
                continue
            if item not in self.ITEM_TO_FIELD:
                continue
            field = self.ITEM_TO_FIELD[item]
            field_to_col.setdefault(field, idx)

        return field_to_col

    def _build_symbol_frame(self, rows: list[list[str]], *, symbol: str) -> pd.DataFrame:
        field_to_col = self._field_columns(rows, symbol=symbol)
        if not field_to_col:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        records: list[dict[str, str]] = []
        for row in rows:
            if not row:
                continue
            date_dt = self._parse_date(row[0] if row else "")
            if date_dt is None:
                continue
            rec = {"date": date_dt}
            for field in self.FIELD_ORDER:
                if field not in field_to_col:
                    continue
                col_idx = field_to_col[field]
                rec[field] = row[col_idx] if col_idx < len(row) else ""
            records.append(rec)

        df = pd.DataFrame.from_records(records)
        if df.empty:
            cols = pd.MultiIndex.from_tuples(
                [(field, symbol) for field in self.FIELD_ORDER if field in field_to_col],
                names=["field", "symbol"],
            )
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=cols, dtype=float)

        df = df.set_index("date").sort_index()
        df.index.name = "date"
        use_fields = [f for f in self.FIELD_ORDER if f in df.columns]
        for field in use_fields:
            df[field] = pd.to_numeric(df[field], errors="coerce")
        df = df.dropna(axis=0, how="all", subset=use_fields)
        df = df.loc[:, use_fields]
        df.columns = pd.MultiIndex.from_tuples([(c, symbol) for c in df.columns], names=["field", "symbol"])
        return self.tools.ensure_datetime_index(df)

    def build(self, **_: object) -> pd.DataFrame:
        rows = self._read_rows(self._resolve_path())
        target_symbols = self._target_symbols()

        frames = [self._build_symbol_frame(rows, symbol=symbol) for symbol in target_symbols]
        frames = [f for f in frames if f.shape[1] > 0]
        if not frames:
            empty_cols = pd.MultiIndex.from_arrays([[], []], names=["field", "symbol"])
            return pd.DataFrame(columns=empty_cols, index=pd.DatetimeIndex([]))

        df = pd.concat(frames, axis=1)
        df = df.sort_index(axis=1, level=[0, 1])
        return self.tools.ensure_datetime_index(df)

    def load(self) -> pd.DataFrame:
        if self.pq.exists():
            df = pd.read_parquet(self.pq)
            return self.tools.ensure_datetime_index(self._maybe_multiindex(df))
        return self.build()

    def save(
        self,
        data: pd.DataFrame,
        *,
        out_path: Path | None = None,
        chunk_rows: int | None = None,
        **_: object,
    ) -> Path:
        dest = out_path or self.pq
        self.tools.save_parquet(data, dest, chunk_rows=chunk_rows)
        return dest

if __name__ == "__main__":
    pipeline = BenchmarkPipeline()
    df = pipeline.build()
    out = pipeline.save(df)
    print(f"saved {out}")
