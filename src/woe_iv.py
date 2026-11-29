"""Weight of Evidence (WoE) và Information Value (IV).

Quy ước (Siddiqi 2006, Credit Risk Scorecards, Wiley):
    good = TARGET == 0  (trả đúng hạn)
    bad  = TARGET == 1  (vỡ nợ)

    WoE_i = ln(DistGood_i / DistBad_i)
    IV    = sum_i (DistGood_i - DistBad_i) * WoE_i

DistGood/DistBad là tỉ lệ của từng bin trong toàn bộ nhóm good/bad, có làm mượt
cộng s=0.5 vào mỗi bin rồi chia cho (tổng + s * số bin) để tránh ln(0) khi một
bin không có good hoặc bad, đồng thời tổng các tỉ lệ vẫn bằng 1.

Chỉ được fit trên phần train (loại holdout) để không rò rỉ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Ngưỡng IV theo Siddiqi (2006), chương về Information Value.
SIDDIQI_BINS = [
    (0.02, "useless"),
    (0.10, "weak"),
    (0.30, "medium"),
    (0.50, "strong"),
    (np.inf, "suspicious"),
]
SIDDIQI_LABELS_VI = {
    "useless": "vô ích (< 0,02)",
    "weak": "yếu (0,02–0,10)",
    "medium": "trung bình (0,10–0,30)",
    "strong": "mạnh (0,30–0,50)",
    "suspicious": "đáng ngờ (> 0,50)",
}

SMOOTH = 0.5
DEFAULT_Q = 10
DEFAULT_MIN_COUNT = 50
MISSING_LABEL = "Missing"
OTHER_LABEL = "Other"


def siddiqi_strength(iv: float) -> str:
    """Phân loại độ mạnh IV theo Siddiqi (2006)."""
    if not np.isfinite(iv):
        return "useless"
    for threshold, name in SIDDIQI_BINS:
        if iv < threshold:
            return name
    return "suspicious"


def _is_categorical(s: pd.Series, max_nunique: int) -> bool:
    if pd.api.types.is_categorical_dtype(s) or s.dtype == object or pd.api.types.is_bool_dtype(s):
        return True
    nunique = int(s.nunique(dropna=True))
    return 0 < nunique <= max_nunique


def _quantile_edges(s: pd.Series, n_bins: int) -> np.ndarray:
    x = pd.to_numeric(s.dropna(), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty:
        return np.array([])
    n_bins = int(max(1, min(n_bins, x.nunique())))
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(x.to_numpy(), qs))
    if len(edges) < 2:
        return np.array([])
    # Mở hai đầu để mọi giá trị (kể cả ngoại biên) rơi vào bin biên.
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _numeric_bin_labels(edges: np.ndarray) -> list[str]:
    labels = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        lo_s = "-inf" if np.isneginf(lo) else f"{lo:.6g}"
        hi_s = "+inf" if np.isposinf(hi) else f"{hi:.6g}"
        labels.append(f"{i}: ({lo_s}, {hi_s}]")
    return labels


def _assign_numeric(s: pd.Series, edges: np.ndarray, labels: list[str]) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = pd.cut(x, bins=edges, labels=labels, include_lowest=True, right=True)
    return out.astype("object").where(x.notna(), MISSING_LABEL)


def _group_rare(s: pd.Series, min_count: int) -> pd.Series:
    raw = s.astype("object").where(s.notna(), MISSING_LABEL)
    counts = raw.value_counts(dropna=False)
    rare = [v for v, n in counts.items() if n < min_count and v != MISSING_LABEL]
    if not rare:
        return raw
    return raw.where(~raw.isin(rare), OTHER_LABEL)


def _woe_iv_from_bins(bins: pd.Series, y: pd.Series, smooth: float = SMOOTH, order: list | None = None) -> pd.DataFrame:
    y = pd.Series(y).astype(int)
    good = y == 0
    bad = y == 1
    tab = (
        pd.DataFrame({"bin": bins, "good": good.astype(int), "bad": bad.astype(int)})
        .groupby("bin", dropna=False)
        .agg(n=("good", "size"), n_good=("good", "sum"), n_bad=("bad", "sum"))
        .reset_index()
    )
    present = set(tab["bin"].tolist())
    if order is None:
        ordered = [b for b in dict.fromkeys(bins.tolist()) if b not in (MISSING_LABEL, OTHER_LABEL)]
    else:
        ordered = [b for b in order if b in present and b not in (MISSING_LABEL, OTHER_LABEL)]
        for b in tab["bin"]:
            if b not in ordered and b not in (MISSING_LABEL, OTHER_LABEL):
                ordered.append(b)
    if OTHER_LABEL in present:
        ordered.append(OTHER_LABEL)
    if MISSING_LABEL in present:
        ordered.append(MISSING_LABEL)
    tab["bin"] = pd.Categorical(tab["bin"], categories=ordered, ordered=True)
    tab = tab.sort_values("bin").reset_index(drop=True)
    n_bins = len(tab)
    n_good = int(good.sum())
    n_bad = int(bad.sum())
    # Làm mượt +0.5: Dist vẫn cộng thành 1.
    tab["dist_good"] = (tab["n_good"] + smooth) / (n_good + smooth * n_bins)
    tab["dist_bad"] = (tab["n_bad"] + smooth) / (n_bad + smooth * n_bins)
    tab["woe"] = np.log(tab["dist_good"] / tab["dist_bad"])
    tab["iv_contrib"] = (tab["dist_good"] - tab["dist_bad"]) * tab["woe"]
    tab["event_rate"] = tab["n_bad"] / tab["n"].clip(lower=1)
    return tab


def bin_series(
    s: pd.Series,
    n_bins: int = DEFAULT_Q,
    min_count: int = DEFAULT_MIN_COUNT,
    edges: np.ndarray | None = None,
    cat_levels: list | None = None,
    is_cat: bool | None = None,
) -> tuple[pd.Series, dict]:
    """Gán nhãn bin. Nếu đã có edges/cat_levels (fit sẵn) thì dùng lại."""
    if is_cat is None:
        is_cat = _is_categorical(s, max_nunique=n_bins)
    if is_cat:
        raw = s.astype("object").where(s.notna(), MISSING_LABEL)
        if cat_levels is None:
            grouped = _group_rare(s, min_count=min_count)
            cat_levels = list(pd.unique(grouped))
            binned = grouped
        else:
            binned = raw.where(raw.isin(cat_levels), OTHER_LABEL)
            # Giá trị hiếm đã gộp lúc fit có thể không nằm trong cat_levels nếu
            # Other không được tạo; khi đó gán Other hoặc giữ nếu Other có sẵn.
            if OTHER_LABEL not in cat_levels:
                binned = binned.where(binned.isin(cat_levels), MISSING_LABEL if False else binned)
                binned = binned.where(binned.isin(cat_levels) | binned.eq(MISSING_LABEL), OTHER_LABEL)
        spec = {"kind": "categorical", "levels": list(cat_levels)}
        return binned.astype("object"), spec

    if edges is None:
        edges = _quantile_edges(s, n_bins=n_bins)
    if edges is None or len(edges) < 2:
        # Hằng số / toàn NaN: một bin giá trị (nếu có) + Missing.
        binned = s.where(s.isna(), "all").astype("object")
        binned = binned.where(s.notna(), MISSING_LABEL)
        spec = {"kind": "numeric", "edges": []}
        return binned, spec
    labels = _numeric_bin_labels(edges)
    binned = _assign_numeric(s, edges, labels)
    spec = {"kind": "numeric", "edges": edges.tolist(), "labels": labels}
    return binned.astype("object"), spec


def woe_iv_for_feature(
    s: pd.Series,
    y: pd.Series,
    n_bins: int = DEFAULT_Q,
    min_count: int = DEFAULT_MIN_COUNT,
    smooth: float = SMOOTH,
    name: str = "",
) -> dict:
    """Tính bảng WoE/IV cho một cột. Trả về iv, bảng bin, và thông tin binning."""
    binned, spec = bin_series(s, n_bins=n_bins, min_count=min_count)
    if spec["kind"] == "numeric":
        order = list(spec.get("labels") or [])
    else:
        order = list(spec.get("levels") or [])
    table = _woe_iv_from_bins(binned, y, smooth=smooth, order=order)
    table.insert(0, "feature", name or getattr(s, "name", ""))
    iv = float(table["iv_contrib"].sum())
    return {
        "feature": name or getattr(s, "name", ""),
        "iv": iv,
        "strength": siddiqi_strength(iv),
        "n_bins": int(len(table)),
        "kind": spec["kind"],
        "n_missing": int(s.isna().sum()),
        "table": table,
        "spec": spec,
    }


def compute_iv_table(
    df: pd.DataFrame,
    features: list[str],
    target: str = "TARGET",
    n_bins: int = DEFAULT_Q,
    min_count: int = DEFAULT_MIN_COUNT,
    smooth: float = SMOOTH,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """IV cho nhiều cột. Trả về bảng xếp hạng và dict feature -> bảng bin."""
    y = df[target]
    rows = []
    bin_tables: dict[str, pd.DataFrame] = {}
    for feat in features:
        if feat not in df.columns:
            continue
        result = woe_iv_for_feature(
            df[feat], y, n_bins=n_bins, min_count=min_count, smooth=smooth, name=feat
        )
        rows.append({
            "feature": result["feature"],
            "iv": result["iv"],
            "strength": result["strength"],
            "n_bins": result["n_bins"],
            "kind": result["kind"],
            "n_missing": result["n_missing"],
            "missing_rate": result["n_missing"] / len(df),
        })
        bin_tables[feat] = result["table"]
    summary = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
    summary["iv_rank"] = np.arange(1, len(summary) + 1)
    return summary, bin_tables
