# -*- coding: utf-8 -*-
"""
Phase 0.5 — 資料契約驗證（EDA 之前的地基，不可跳過）

職責：在動任何 EDA / 模型之前，逐項驗證 SECOM 原始資料是否與藍圖描述一致，
      並把驗證結果寫成資料契約摘要 docs/data-contract.md。
      本腳本只做「驗證與描述」，不做任何前處理或建模，無洩漏風險。

對照藍圖 Phase 0.5 檢查項目：
  1) 欄位數與型別           2) 標籤編碼方向（-1=pass / +1=fail，最隱蔽的坑）
  3) 值域 sanity / sentinel  4) 逐欄缺失率（標記 >20% / >90%）
  5) 重複列 / 時間戳         6) 時間範圍 + 時間外推 hold-out 可行性評估

輸出：
  - 終端摘要（純數字，便於核對）
  - docs/data-contract.md（完整繁中契約摘要）

執行：.venv/Scripts/python src/00_data_contract.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 終端輸出強制 utf-8，避免 Windows console 編碼造成亂碼
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- 路徑（以專案根為基準，腳本位於 src/）----
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "uci-secom.csv"
DOC_OUT = ROOT / "docs" / "data-contract.md"

LABEL_COL = "Pass/Fail"
TIME_COL = "Time"

# 藍圖宣稱的感測特徵數（用來比對實際值，差異須入契約）
BLUEPRINT_N_FEATURES = 591


def main() -> None:
    # ---------- 載入 ----------
    df = pd.read_csv(RAW_CSV)
    n_rows, n_cols = df.shape

    feature_cols = [c for c in df.columns if c not in (TIME_COL, LABEL_COL)]
    n_features = len(feature_cols)

    # ---------- 1) 欄位與型別 ----------
    has_time = TIME_COL in df.columns
    has_label = LABEL_COL in df.columns
    # 特徵欄是否皆為數值型
    non_numeric_features = [
        c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])
    ]
    # timestamp 解析
    ts = pd.to_datetime(df[TIME_COL], errors="coerce")
    n_bad_ts = int(ts.isna().sum())

    # ---------- 2) 標籤編碼方向 ----------
    label_counts = df[LABEL_COL].value_counts(dropna=False).sort_index()
    unexpected_labels = [v for v in df[LABEL_COL].dropna().unique() if v not in (-1, 1)]
    n_pass = int((df[LABEL_COL] == -1).sum())
    n_fail = int((df[LABEL_COL] == 1).sum())
    fail_rate = n_fail / n_rows
    # 獨立佐證：+1 是否為少數類，且 fail 率是否落在 SECOM 已知 ~6.6%
    plus1_is_minority = n_fail < n_pass
    fail_rate_matches_known = abs(fail_rate - 0.066) < 0.01

    # ---------- 3) 值域 sanity / sentinel ----------
    feat = df[feature_cols]
    # 逐欄唯一值數（去 NaN）→ 找零變異
    nunique = feat.nunique(dropna=True)
    zero_var_cols = nunique[nunique <= 1].index.tolist()
    # 近零變異：唯一值 == 2
    near_zero_var_cols = nunique[nunique == 2].index.tolist()
    # 全域數值範圍
    global_min = float(np.nanmin(feat.to_numpy(dtype="float64")))
    global_max = float(np.nanmax(feat.to_numpy(dtype="float64")))
    # sentinel 疑慮：某單一值在欄內佔比 > 50%（非 NaN 計）
    dominant_value_cols = []
    for c in feature_cols:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        top_frac = s.value_counts(normalize=True).iloc[0]
        if top_frac > 0.5:
            dominant_value_cols.append((c, float(top_frac), float(s.value_counts().index[0])))

    # ---------- 4) 缺失率 ----------
    miss_rate = feat.isna().mean().sort_values(ascending=False)
    cols_gt_90 = miss_rate[miss_rate > 0.90].index.tolist()
    cols_gt_50 = miss_rate[miss_rate > 0.50].index.tolist()
    cols_gt_20 = miss_rate[miss_rate > 0.20].index.tolist()
    overall_missing = float(feat.isna().to_numpy().mean())
    cols_no_missing = int((miss_rate == 0).sum())

    # ---------- 5) 重複列 / 時間戳 ----------
    dup_full_rows = int(df.duplicated().sum())                       # 含 Time 的整列重複
    dup_feature_rows = int(df[feature_cols].duplicated().sum())      # 僅特徵重複
    dup_timestamps = int(df[TIME_COL].duplicated().sum())           # 重複時間戳

    # ---------- 6) 時間範圍 + 時間外推 hold-out 可行性 ----------
    ts_valid = ts.dropna()
    t_min, t_max = ts_valid.min(), ts_valid.max()
    span_days = (t_max - t_min).days
    is_sorted_in_file = bool(ts_valid.is_monotonic_increasing)

    # 依時間排序後，評估「取最晚 q 比例當 hold-out」時 fail 落在測試集的數量
    order = ts.argsort(kind="stable")
    label_sorted = df[LABEL_COL].to_numpy()[order.to_numpy()]
    feas_rows = []
    for q in (0.20, 0.25, 0.30):
        cut = int(round(n_rows * (1 - q)))
        test_labels = label_sorted[cut:]
        train_labels = label_sorted[:cut]
        feas_rows.append(
            (q, len(test_labels), int((test_labels == 1).sum()),
             len(train_labels), int((train_labels == 1).sum()))
        )

    # ================= 終端摘要（純數字，便於核對）=================
    print("=" * 60)
    print("[Phase 0.5] SECOM 資料契約驗證 — 終端摘要")
    print("=" * 60)
    print(f"rows={n_rows}  cols={n_cols}  features={n_features} (blueprint={BLUEPRINT_N_FEATURES})")
    print(f"has Time={has_time}  has Pass/Fail={has_label}  bad_timestamps={n_bad_ts}")
    print(f"non_numeric_feature_cols={len(non_numeric_features)}")
    print(f"label counts: pass(-1)={n_pass}  fail(+1)={n_fail}  fail_rate={fail_rate:.4f}")
    print(f"unexpected_label_values={unexpected_labels}")
    print(f"+1_is_minority={plus1_is_minority}  fail_rate~6.6%={fail_rate_matches_known}")
    print(f"global feature min={global_min:.4g}  max={global_max:.4g}")
    print(f"zero_var_cols={len(zero_var_cols)}  near_zero_var(==2)_cols={len(near_zero_var_cols)}")
    print(f"dominant_value(>50%)_cols={len(dominant_value_cols)}")
    print(f"overall_missing={overall_missing:.4f}  cols_no_missing={cols_no_missing}")
    print(f"missing >90%: {len(cols_gt_90)} cols | >50%: {len(cols_gt_50)} | >20%: {len(cols_gt_20)}")
    print(f"dup_full_rows={dup_full_rows}  dup_feature_rows={dup_feature_rows}  dup_timestamps={dup_timestamps}")
    print(f"time range: {t_min} ~ {t_max}  span_days={span_days}  sorted_in_file={is_sorted_in_file}")
    print("time-holdout feasibility (q=test 尾比例):")
    for q, n_te, f_te, n_tr, f_tr in feas_rows:
        print(f"  q={q:.2f}: test_n={n_te} test_fail={f_te} | train_n={n_tr} train_fail={f_tr}")
    print("=" * 60)

    # ================= 寫入 docs/data-contract.md =================
    write_contract_md(
        DOC_OUT,
        dict(
            n_rows=n_rows, n_cols=n_cols, n_features=n_features,
            non_numeric_features=non_numeric_features, n_bad_ts=n_bad_ts,
            n_pass=n_pass, n_fail=n_fail, fail_rate=fail_rate,
            label_counts=label_counts, unexpected_labels=unexpected_labels,
            plus1_is_minority=plus1_is_minority, fail_rate_matches_known=fail_rate_matches_known,
            global_min=global_min, global_max=global_max,
            zero_var_cols=zero_var_cols, near_zero_var_cols=near_zero_var_cols,
            dominant_value_cols=dominant_value_cols,
            overall_missing=overall_missing, cols_no_missing=cols_no_missing,
            cols_gt_90=cols_gt_90, cols_gt_50=cols_gt_50, cols_gt_20=cols_gt_20,
            miss_rate=miss_rate,
            dup_full_rows=dup_full_rows, dup_feature_rows=dup_feature_rows,
            dup_timestamps=dup_timestamps,
            t_min=t_min, t_max=t_max, span_days=span_days,
            is_sorted_in_file=is_sorted_in_file, feas_rows=feas_rows,
        ),
    )
    print(f"已寫入：{DOC_OUT.relative_to(ROOT)}")


def write_contract_md(path: Path, d: dict) -> None:
    """以驗證結果組出繁中資料契約摘要。"""
    top_missing = d["miss_rate"].head(5)
    top_missing_str = "\n".join(
        f"  - `{col}`：{rate*100:.1f}%" for col, rate in top_missing.items()
    )
    feas_str = "\n".join(
        f"| {q:.0%} | {n_te} | **{f_te}** | {n_tr} | {f_tr} |"
        for q, n_te, f_te, n_tr, f_tr in d["feas_rows"]
    )
    label_ok = "✅ 一致" if (d["plus1_is_minority"] and d["fail_rate_matches_known"]) else "⚠️ 需人工確認"
    feat_diff = (
        f"⚠️ 與藍圖不符：藍圖宣稱 {BLUEPRINT_N_FEATURES}，實際 {d['n_features']}"
        if d["n_features"] != BLUEPRINT_N_FEATURES else "✅ 與藍圖一致"
    )

    md = f"""# 資料契約驗證摘要（Phase 0.5）

> 由 `src/00_data_contract.py` 自動產出，數字皆可一鍵重建。
> 原始資料：`data/uci-secom.csv`。本階段只做驗證與描述，無前處理、無洩漏。

## 0. 結論速覽
- 資料規模：**{d['n_rows']} 筆 × {d['n_cols']} 欄**（{d['n_features']} 個感測特徵 + `Time` + `Pass/Fail`）。
- 感測特徵數：{feat_diff}。
- 標籤映射方向：**`-1 = pass`、`+1 = fail`**，{label_ok}（詳見第 2 節獨立佐證）。
- fail 率：**{d['fail_rate']*100:.2f}%**（fail {d['n_fail']} 筆 / pass {d['n_pass']} 筆）。
- 時間外推 hold-out 可行性：**待使用者確認**（詳見第 6 節，晚期測試集 fail 數偏少）。

## 1. 欄位數與型別
- 總欄位：{d['n_cols']}（`Time` + 特徵 `0`..`589` + `Pass/Fail`）。
- 感測特徵：{d['n_features']} 個。{feat_diff}
  - 說明：UCI SECOM 標準版即為 590 個感測特徵，藍圖「591」為描述誤差，以實際 590 為準。
- 非數值型特徵欄：{len(d['non_numeric_features'])} 個 → {'無' if not d['non_numeric_features'] else d['non_numeric_features']}
- timestamp 無法解析筆數：{d['n_bad_ts']}

## 2. 標籤編碼方向（最隱蔽的坑，必須正面確認）
原始 `Pass/Fail` 取值分佈：
```
{d['label_counts'].to_string()}
```
- 預期外標籤值：{d['unexpected_labels'] if d['unexpected_labels'] else '無（只有 -1 與 +1）'}
- **獨立佐證（不靠假設、用資料本身驗證映射方向）**：
  1. `+1` 為少數類：{d['plus1_is_minority']}（fail 應為稀缺事件）。
  2. `+1` 佔比 {d['fail_rate']*100:.2f}% ≈ SECOM 已知 fail 率 ~6.6%：{d['fail_rate_matches_known']}。
  3. 對照 UCI SECOM 官方規格：`-1` 為 pass（良品）、`+1` 為 fail（瑕疵）。
- **結論：採用 `-1 = pass`、`+1 = fail`。下游一律以「fail 為正類、risk_score 越大越像 fail」對齊。**

## 3. 值域 sanity 與 sentinel 疑慮
- 全域特徵數值範圍：min = {d['global_min']:.4g}，max = {d['global_max']:.4g}。
- 零變異欄（唯一值 ≤ 1）：**{len(d['zero_var_cols'])} 欄** → Phase 1 應移除（不帶資訊）。
- 近零變異欄（唯一值 == 2）：{len(d['near_zero_var_cols'])} 欄 → Phase 1 共線/低變異檢視時一併評估。
- 單一值佔比 > 50% 的欄：{len(d['dominant_value_cols'])} 欄（疑似 sentinel／佔位值，Phase 1 EDA 須注意，勿誤當連續特徵）。

## 4. 缺失率
- 整體缺失率：{d['overall_missing']*100:.2f}%。
- 無任何缺失的欄：{d['cols_no_missing']} 欄。
- **缺失 > 90% 的欄：{len(d['cols_gt_90'])} 欄**（SECOM 已知特性，Phase 1 高缺失門檻刪除的對象）。
- 缺失 > 50% 的欄：{len(d['cols_gt_50'])} 欄。
- 缺失 > 20% 的欄：{len(d['cols_gt_20'])} 欄。
- 缺失率最高的前 5 欄：
{top_missing_str}

## 5. 重複列與時間戳
- 整列重複（含 `Time`）：{d['dup_full_rows']} 筆。
- 僅特徵重複（不含 `Time`/標籤）：{d['dup_feature_rows']} 筆。
- 重複時間戳：{d['dup_timestamps']} 筆 → {'有重複，Phase 1 須評估是否為同批量測' if d['dup_timestamps'] > 0 else '無重複'}。

## 6. 時間範圍與「時間外推 hold-out」可行性
- 時間範圍：**{d['t_min']} ～ {d['t_max']}**，跨度約 **{d['span_days']} 天（約 {d['span_days']/30:.1f} 個月）**。
- 檔案內是否已依時間排序：{d['is_sorted_in_file']}。
- 「取最晚 q 比例當 hold-out 測試集」時，fail 落點：

| 尾端測試比例 q | 測試集筆數 | 測試集 fail 數 | 訓練集筆數 | 訓練集 fail 數 |
|---|---|---|---|---|
{feas_str}

- **判讀**：跨度雖約 11 個月足以觀察製程漂移，但 fail 全資料僅 {d['n_fail']} 筆；
  取最晚 20%~30% 當測試集時，落在測試集的 fail 僅約上表數量，**PR-AUC / lift 的 bootstrap CI 會非常寬、檢定力不足**。
- **這正是藍圖預警的「純時間切割→測試集 fail 太少」張力。**
- **裁示結果（2026-06-21 使用者確認）**：保留時間外推 hold-out（取最晚 **q=0.25**），
  但**降為「定性穩健性檢查」**——只看製程漂移/時間洩漏的方向，不追求統計顯著、不下頭條結論。
  詳見 `docs/evaluation-framework.md` 軌二。

## 7. 對後續階段的決策性影響
1. 特徵數定為 590；零變異 {len(d['zero_var_cols'])} 欄、高缺失（>90%）{len(d['cols_gt_90'])} 欄為 Phase 1 清理首要對象。
2. 標籤方向已用資料獨立佐證鎖定，消除「靜默全錯」風險。
3. 時間外推 hold-out 可行性受 fail 稀缺限制 → **已裁示保留 q=0.25 hold-out 作定性穩健性檢查**（非顯著性結論來源）。
"""
    path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
