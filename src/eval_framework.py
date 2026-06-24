# -*- coding: utf-8 -*-
"""
統一評估框架（Phase 0 協定的可執行版本）— 全專案共用基礎建設

把 docs/evaluation-framework.md 的協定落成可重用函式，後續 Phase 1~5 一律 import 本模組：
  - 共用常數（SEED、路徑、欄名、門檻）
  - 統一指標：PR-AUC、top-k% lift、低 FPR partial AUC、trivial baseline
  - 防洩漏 CV：重複分層 K-fold 的 out-of-fold（OOF）風險分數產生器（fit 只在訓練 fold）
  - bootstrap 信賴區間（分層 resample）

設計原則（KISS）：本模組只提供「算指標」與「跑防洩漏 CV」兩類純函式，不內建任何模型；
模型由各 Phase 以 fit_predict 回呼傳入，確保「前處理只在訓練 fold fit」這條鐵則由框架強制。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ---- 共用常數 ----
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "uci-secom.csv"
DATA_PROC = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
FIGURES = ROOT / "reports" / "figures"

TIME_COL = "Time"
LABEL_COL = "Pass/Fail"

# 標籤對齊（Phase 0.5 鎖定）：fail 為正類 = 1，pass = 0
#   原始 +1=fail → 1，-1=pass → 0
def to_binary_label(raw_label: pd.Series) -> pd.Series:
    """原始 Pass/Fail(-1/+1) → 二元標籤(0=pass, 1=fail)。"""
    return (raw_label == 1).astype(int)


# 驗證協定參數（Phase 0）
HOLDOUT_FRAC = 0.25          # 軌二時間外推 hold-out 取最晚 25%（定性檢查）
CV_N_SPLITS = 5              # 軌一 分層 K-fold
CV_N_REPEATS = 5            # 軌一 重複次數
TOP_K_LIST = (0.01, 0.05, 0.10)   # top-k% lift 的 k
PARTIAL_AUC_MAX_FPR = 0.10  # 低 FPR partial AUC 區間

# 特徵清理門檻（Phase 1，全域結構性決定，報告須揭露）
MISSING_DROP_THRESHOLD = 0.50    # 主門檻：缺失率 > 50% 刪除
MISSING_DROP_SENSITIVITY = 0.60  # 敏感度對照門檻


# ============================================================
# 一、統一指標（全部吃 risk_score：越大越像 fail；y：1=fail, 0=pass）
# ============================================================
def pr_auc(y_true: np.ndarray, risk_score: np.ndarray) -> float:
    """PR-AUC（average precision）。隨機基準 = 盛行率。"""
    return float(average_precision_score(y_true, risk_score))


def top_k_lift(y_true: np.ndarray, risk_score: np.ndarray, k: float) -> float:
    """top-k% lift：取風險最高前 k% 樣本，其 fail 濃度 ÷ 全體 fail 率。隨機=1.0。"""
    y_true = np.asarray(y_true)
    n = len(y_true)
    n_top = max(1, int(round(n * k)))
    order = np.argsort(-np.asarray(risk_score), kind="stable")
    top_idx = order[:n_top]
    base_rate = y_true.mean()
    if base_rate == 0:
        return float("nan")
    top_rate = y_true[top_idx].mean()
    return float(top_rate / base_rate)


def partial_auc_low_fpr(y_true: np.ndarray, risk_score: np.ndarray,
                        max_fpr: float = PARTIAL_AUC_MAX_FPR) -> float:
    """低 FPR 區（FPR ≤ max_fpr）的 McClish 標準化 partial AUC。隨機=0.5。"""
    return float(roc_auc_score(y_true, risk_score, max_fpr=max_fpr))


def trivial_baseline(y_true: np.ndarray) -> dict:
    """全猜 pass 的 trivial baseline：戳破 accuracy 假象。"""
    y_true = np.asarray(y_true)
    prevalence = float(y_true.mean())
    return {
        "accuracy_all_pass": float(1 - prevalence),  # 全猜 pass 的 accuracy
        "recall_fail_all_pass": 0.0,                  # 抓到的 fail 數 = 0
        "pr_auc_random": prevalence,                  # PR-AUC 隨機基準
    }


def all_metrics(y_true: np.ndarray, risk_score: np.ndarray) -> dict:
    """一次算齊統一指標。"""
    out = {
        "pr_auc": pr_auc(y_true, risk_score),
        "partial_auc_low_fpr": partial_auc_low_fpr(y_true, risk_score),
    }
    for k in TOP_K_LIST:
        out[f"lift_top{int(k*100)}"] = top_k_lift(y_true, risk_score, k)
    return out


# ============================================================
# 二、bootstrap 信賴區間（分層 resample，保持 pass/fail 比例）
# ============================================================
def bootstrap_ci(metric_fn: Callable[[np.ndarray, np.ndarray], float],
                 y_true: np.ndarray, risk_score: np.ndarray,
                 n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = SEED) -> tuple[float, float, float]:
    """對給定指標做分層 bootstrap，回傳 (點估計, CI 下界, CI 上界)。"""
    y_true = np.asarray(y_true)
    risk_score = np.asarray(risk_score)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    point = metric_fn(y_true, risk_score)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ps = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ns = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([ps, ns])
        boots[b] = metric_fn(y_true[idx], risk_score[idx])
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return float(point), lo, hi


# ============================================================
# 三、防洩漏 CV：重複分層 K-fold 的 OOF 風險分數
# ============================================================
def cv_oof_scores(
    X: pd.DataFrame,
    y: np.ndarray,
    fit_predict: Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray],
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    seed: int = SEED,
) -> np.ndarray:
    """
    對每個 repeat 跑分層 K-fold，產生「每筆樣本的 out-of-fold 風險分數」。

    防洩漏鐵則由本框架強制：fit_predict 只會拿到「該 fold 的訓練子集」做 fit，
    再對驗證子集輸出風險分數；任何補值/標準化/模型都在 fit_predict 內部、只見訓練資料。

    參數
    ----
    X : 特徵（可含 NaN，由 fit_predict 內部處理）
    y : 二元標籤（1=fail, 0=pass）
    fit_predict(X_train, y_train, X_val) -> risk_score(X_val)，越大越像 fail

    回傳
    ----
    oof : shape (n_repeats, n_samples)，每列是一次 repeat 的全樣本 OOF 風險分數
    """
    y = np.asarray(y)
    n = len(y)
    oof = np.full((n_repeats, n), np.nan)
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr_idx, va_idx in skf.split(X, y):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            scores = fit_predict(X_tr, y[tr_idx], X_va)
            oof[r, va_idx] = np.asarray(scores).ravel()
    return oof


def summarize_oof(y_true: np.ndarray, oof: np.ndarray,
                  n_boot: int = 1000, seed: int = SEED) -> dict:
    """
    把 cv_oof_scores 的輸出整理成可報告結果：
      - 以「跨 repeat 平均的每筆 OOF 分數」算主指標 + bootstrap CI（樣本不確定性）
      - 各指標的跨 repeat 標準差（切割不確定性）
    """
    y_true = np.asarray(y_true)
    mean_oof = np.nanmean(oof, axis=0)  # 每筆樣本跨 repeat 平均分數（較穩定）

    # 主指標（在平均 OOF 上）+ bootstrap CI
    result = {}
    metric_fns = {
        "pr_auc": pr_auc,
        "partial_auc_low_fpr": partial_auc_low_fpr,
    }
    for k in TOP_K_LIST:
        metric_fns[f"lift_top{int(k*100)}"] = lambda yt, s, _k=k: top_k_lift(yt, s, _k)

    for name, fn in metric_fns.items():
        point, lo, hi = bootstrap_ci(fn, y_true, mean_oof, n_boot=n_boot, seed=seed)
        result[name] = {"point": point, "ci_low": lo, "ci_high": hi}

    # 跨 repeat 變異（每個 repeat 各自算指標）
    per_repeat = {name: [] for name in metric_fns}
    for r in range(oof.shape[0]):
        s = oof[r]
        for name, fn in metric_fns.items():
            per_repeat[name].append(fn(y_true, s))
    for name in metric_fns:
        arr = np.asarray(per_repeat[name], dtype=float)
        result[name]["repeat_mean"] = float(np.mean(arr))
        result[name]["repeat_std"] = float(np.std(arr, ddof=1))

    result["_prevalence"] = float(y_true.mean())
    return result


# ============================================================
# 四、資料載入 + 時間切分（dev / 時間外推 hold-out）
# ============================================================
def safe_write_image(fig, path, width: int = 1000, height: int = 600,
                     scale: int = 2, retries: int = 3) -> bool:
    """
    穩健輸出 plotly 靜態圖：kaleido 在 Windows 偶發「無法關閉 Chromium 子行程」teardown 例外，
    此處重試數次；最終仍失敗則印警告並回傳 False（圖為非關鍵產出，不讓它拖垮核心結果）。
    """
    import time as _t
    last = None
    for _ in range(retries):
        try:
            fig.write_image(str(path), width=width, height=height, scale=scale)
            return True
        except Exception as e:  # noqa: BLE001
            last = e
            _t.sleep(2)
    print(f"  [警告] 圖輸出失敗（kaleido，已重試 {retries} 次）：{Path(path).name} — {last}")
    return False


def load_raw() -> pd.DataFrame:
    """載入原始 CSV，解析 Time，加上二元標籤欄 y。"""
    df = pd.read_csv(DATA_RAW)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    # 以 concat 一次接上 y，避免在寬表（592 欄）逐欄 insert 觸發 pandas 碎片化警告
    y = pd.Series(to_binary_label(df[LABEL_COL]).to_numpy(), name="y", index=df.index)
    df = pd.concat([df, y], axis=1)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """感測特徵欄名（排除 Time / Pass/Fail / y）。"""
    return [c for c in df.columns if c not in (TIME_COL, LABEL_COL, "y")]


def time_split(df: pd.DataFrame, holdout_frac: float = HOLDOUT_FRAC):
    """
    依 timestamp 排序，最晚 holdout_frac 當時間外推 hold-out（軌二，定性、只碰一次），
    其餘為開發集 dev（軌一，重複分層 K-fold）。回傳 (dev_df, holdout_df)，皆已依時間排序。
    """
    ordered = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    n = len(ordered)
    cut = int(round(n * (1 - holdout_frac)))
    dev = ordered.iloc[:cut].reset_index(drop=True)
    holdout = ordered.iloc[cut:].reset_index(drop=True)
    return dev, holdout
