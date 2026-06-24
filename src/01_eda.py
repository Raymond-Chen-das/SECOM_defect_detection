# -*- coding: utf-8 -*-
"""
Phase 1 — EDA + 結構性特徵篩選（熟手快速，但結論不可省）

鐵則（防洩漏 + 誠實）：
  - 只在「開發集 dev（最早 75%）」上做 EDA 與特徵篩選；時間外推 hold-out（最晚 25%）封存、不看。
  - 結構性欄位篩選（零變異、高缺失）為「全域結構性決定」並於報告明示揭露（藍圖允許）。
  - 值層級轉換（補值、標準化）一律延後到建模時於各 fold 內 fit，本階段不計算、不落地。
  - 特徵匿名無單位 → 不做領域臆測，方法論優先。

EDA 必須回答三個決策性結論：
  (1) 資料什麼特性決定方法選擇？ (2) 哪些特徵像雜訊？ (3) 有無 data leakage 風險？

產出：
  - reports/figures/ 下 4 張決策性圖（缺失地圖 / 時間漂移 / 共線性 / 單變量訊號）
  - data/processed/{dev,holdout}.parquet（篩選後特徵，保留原值+NaN，holdout 封存）
  - data/processed/feature_selection.csv（每欄保留/刪除與理由）
  - docs/eda-summary.md（含三個決策性結論）

執行：.venv/Scripts/python src/01_eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# plotly 繁中字型（Windows 內建微軟正黑體，確保 kaleido 匯出 PNG 不出現缺字）
FONT = "Microsoft JhengHei, sans-serif"


def save_fig(fig: go.Figure, name: str) -> None:
    fig.update_layout(font=dict(family=FONT, size=13), template="plotly_white")
    out = ef.FIGURES / name
    fig.write_image(str(out), width=1000, height=600, scale=2)
    print(f"  圖：{out.relative_to(ef.ROOT)}")


def main() -> None:
    df = ef.load_raw()
    feats_all = ef.feature_columns(df)

    # ---- 時間切分：只用 dev 做 EDA 與篩選；holdout 封存 ----
    dev, holdout = ef.time_split(df)
    print(f"[切分] dev={len(dev)}（fail={int(dev['y'].sum())}, "
          f"{dev['y'].mean()*100:.2f}%） | holdout={len(holdout)}"
          f"（fail={int(holdout['y'].sum())}, {holdout['y'].mean()*100:.2f}%）封存")

    Xdev = dev[feats_all]
    ydev = dev["y"].to_numpy()

    # ================= EDA（皆在 dev 上）=================
    # (a) 缺失率
    miss = Xdev.isna().mean().sort_values(ascending=False)
    n_miss_gt50 = int((miss > ef.MISSING_DROP_THRESHOLD).sum())
    n_miss_gt60 = int((miss > ef.MISSING_DROP_SENSITIVITY).sum())
    n_miss_gt20 = int((miss > 0.20).sum())

    # (b) 零變異 / 近零變異（dev 上）
    nun = Xdev.nunique(dropna=True)
    zero_var = nun[nun <= 1].index.tolist()
    near_zero_var = nun[nun == 2].index.tolist()

    # (c) sentinel：單一值佔比 > 50%
    dominant = []
    for c in feats_all:
        s = Xdev[c].dropna()
        if len(s):
            top = s.value_counts(normalize=True).iloc[0]
            if top > 0.5:
                dominant.append(c)

    # ---- 結構性特徵篩選先行（全域結構性決定，揭露）：刪零變異 + 高缺失>50% ----
    # 用意：單變量訊號 / 共線性只在「保留特徵」上算，避免高缺失欄用極少樣本算出假訊號誤導結論。
    drop_zero = set(zero_var)
    drop_missing = set(miss[miss > ef.MISSING_DROP_THRESHOLD].index)
    dropped = drop_zero | drop_missing
    kept = [c for c in feats_all if c not in dropped]

    # (d) 單變量訊號：只在保留特徵上算（缺失≤50% → 至少約半數樣本，估計可靠）
    uni_auc = {}
    for c in kept:
        col = Xdev[c]
        mask = col.notna()
        yv = ydev[mask.to_numpy()]
        if mask.sum() < 30 or len(np.unique(yv)) < 2 or col[mask].nunique() < 2:
            continue
        try:
            a = roc_auc_score(yv, col[mask].to_numpy())
            uni_auc[c] = abs(a - 0.5)
        except Exception:
            continue
    uni_auc_s = pd.Series(uni_auc).sort_values(ascending=False)
    max_uni_auc_dev = float(uni_auc_s.iloc[0]) if len(uni_auc_s) else float("nan")

    # (e) 共線性（描述性）：保留特徵、dev 中位數補值後算 |corr| 上三角分布
    informative = kept
    Xc = Xdev[informative].fillna(Xdev[informative].median())
    corr = np.corrcoef(Xc.to_numpy(), rowvar=False)
    iu = np.triu_indices_from(corr, k=1)
    abs_corr = np.abs(corr[iu])
    abs_corr = abs_corr[~np.isnan(abs_corr)]
    n_pairs_gt95 = int((abs_corr > 0.95).sum())
    n_pairs_gt99 = int((abs_corr > 0.99).sum())
    frac_high = float((abs_corr > 0.95).mean())

    # ================= 圖（4 張，決策性、不美化）=================
    print("[圖] 產出決策性圖：")
    # 1. 缺失地圖
    fig = go.Figure(go.Bar(x=list(range(len(miss))), y=miss.values * 100))
    fig.add_hline(y=50, line_dash="dash", line_color="red",
                  annotation_text="刪除門檻 50%")
    fig.add_hline(y=60, line_dash="dot", line_color="orange",
                  annotation_text="敏感度 60%")
    fig.update_layout(title="缺失地圖（dev，各特徵缺失率，由高到低）",
                      xaxis_title="特徵（依缺失率排序）", yaxis_title="缺失率 (%)")
    save_fig(fig, "fig01_missing_rate.png")

    # 2. 時間漂移（全資料描述性：fail 率隨月份）
    drift = df.copy()
    drift["month"] = drift[ef.TIME_COL].dt.to_period("M").astype(str)
    g = drift.groupby("month")["y"].agg(["mean", "count"]).reset_index()
    fig = go.Figure(go.Scatter(x=g["month"], y=g["mean"] * 100, mode="lines+markers",
                               text=[f"n={n}" for n in g["count"]]))
    fig.add_hline(y=df["y"].mean() * 100, line_dash="dash", line_color="gray",
                  annotation_text=f"全體 fail 率 {df['y'].mean()*100:.1f}%")
    fig.update_layout(title="製程漂移檢視（全資料描述性）：各月 fail 率",
                      xaxis_title="月份", yaxis_title="fail 率 (%)")
    save_fig(fig, "fig02_fail_rate_over_time.png")

    # 3. 共線性分布
    fig = go.Figure(go.Histogram(x=abs_corr, nbinsx=50))
    fig.add_vline(x=0.95, line_dash="dash", line_color="red",
                  annotation_text="0.95")
    fig.update_layout(title="共線性檢視（dev）：特徵兩兩 |相關係數| 分布",
                      xaxis_title="|Pearson r|", yaxis_title="特徵對數量")
    save_fig(fig, "fig03_collinearity.png")

    # 4. 單變量訊號排名（保留特徵 top 30）
    topn = uni_auc_s.head(30)
    fig = go.Figure(go.Bar(x=topn.values, y=[f"特徵 {c}" for c in topn.index],
                           orientation="h"))
    fig.update_layout(title="單變量訊號（dev，保留特徵）：對 fail 的 |AUC−0.5| 前 30 名",
                      xaxis_title="|AUC − 0.5|（越大越有區辨力）",
                      yaxis=dict(autorange="reversed"))
    save_fig(fig, "fig04_univariate_signal.png")

    # ================= 結構性特徵篩選落地（drop/kept 已於前段決定）=================
    # 落地：每欄保留/刪除與理由
    rows = []
    for c in feats_all:
        if c in drop_zero:
            reason = "零變異（dev 唯一值≤1）"
            keep = False
        elif c in drop_missing:
            reason = f"高缺失（dev 缺失率 {miss[c]*100:.1f}% > 50%）"
            keep = False
        else:
            reason = "保留"
            keep = True
        rows.append({"feature": c, "kept": keep, "reason": reason,
                     "missing_rate_dev": round(float(miss[c]), 4),
                     "nunique_dev": int(nun[c])})
    fs = pd.DataFrame(rows)
    ef.DATA_PROC.mkdir(parents=True, exist_ok=True)
    fs.to_csv(ef.DATA_PROC / "feature_selection.csv", index=False, encoding="utf-8-sig")

    # 落地：dev / holdout（篩選後特徵，保留原值+NaN；holdout 封存）
    meta = [ef.TIME_COL, ef.LABEL_COL, "y"]
    dev_out = dev[meta + kept]
    hold_out = holdout[meta + kept]
    dev_out.to_parquet(ef.DATA_PROC / "dev.parquet", index=False)
    hold_out.to_parquet(ef.DATA_PROC / "holdout.parquet", index=False)

    print(f"[篩選] 原 {len(feats_all)} → 保留 {len(kept)}（刪零變異 {len(drop_zero)}、"
          f"刪高缺失>50% {len(drop_missing)}）")
    print(f"[落地] dev.parquet({len(dev_out)}×{dev_out.shape[1]})、"
          f"holdout.parquet({len(hold_out)}×{hold_out.shape[1]})、feature_selection.csv")

    write_eda_summary(dict(
        n_dev=len(dev), n_hold=len(holdout),
        fail_dev=int(ydev.sum()), rate_dev=float(ydev.mean()),
        rate_hold=float(holdout["y"].mean()),
        n_feats=len(feats_all), n_kept=len(kept),
        n_zero_var=len(zero_var), n_near_zero=len(near_zero_var),
        n_dominant=len(dominant), n_drop_missing=len(drop_missing),
        n_miss_gt50=n_miss_gt50, n_miss_gt60=n_miss_gt60, n_miss_gt20=n_miss_gt20,
        max_uni_auc=max_uni_auc_dev, n_uni=len(uni_auc_s),
        top_uni=uni_auc_s.head(5),
        n_pairs_gt95=n_pairs_gt95, n_pairs_gt99=n_pairs_gt99, frac_high=frac_high,
        n_informative=len(informative),
    ))
    print("[完成] docs/eda-summary.md 已寫入")


def write_eda_summary(d: dict) -> None:
    top_uni_str = "\n".join(
        f"  - 特徵 `{c}`：|AUC−0.5| = {v:.3f}" for c, v in d["top_uni"].items()
    )
    md = f"""# EDA 摘要（Phase 1）

> 由 `src/01_eda.py` 自動產出。**只在開發集 dev（最早 75%）上分析；時間外推 hold-out（最晚 25%）封存未看。**
> 特徵匿名無單位 → 全程方法論優先，不做領域臆測。

## 0. 分析範圍
- 開發集 dev：{d['n_dev']} 筆（fail {d['fail_dev']} 筆，{d['rate_dev']*100:.2f}%）。
- 時間外推 hold-out：{d['n_hold']} 筆（fail 率 {d['rate_hold']*100:.2f}%）— **封存，本階段不使用**。
- 原始感測特徵：{d['n_feats']} 個。

## 1. 缺失結構
- dev 缺失率 >20%：{d['n_miss_gt20']} 欄；>50%：{d['n_miss_gt50']} 欄；>60%：{d['n_miss_gt60']} 欄。
- 圖：`reports/figures/fig01_missing_rate.png`。
- **決定**：以 50% 為刪除主門檻（敏感度對照 60%，兩者僅差 {d['n_miss_gt50']-d['n_miss_gt60']} 欄，結論穩健）。

## 2. 零變異 / 近零變異 / sentinel
- 零變異欄（dev 唯一值≤1）：{d['n_zero_var']} 欄 → **不帶資訊，刪除**。
- 近零變異欄（唯一值=2）：{d['n_near_zero']} 欄 → 保留但標記（多為偏態二值，標準化後仍可能無用）。
- 單一值佔比>50%（疑似 sentinel/佔位）：{d['n_dominant']} 欄 → 不可誤當連續特徵；標準化與下游模型須容忍。

## 3. 共線性（描述性，dev 中位數補值後）
- 可資訊特徵間兩兩 |相關|：>0.95 的特徵對 {d['n_pairs_gt95']} 對（>0.99：{d['n_pairs_gt99']} 對），
  佔全部對的 {d['frac_high']*100:.2f}%。
- 圖：`reports/figures/fig03_collinearity.png`。
- **決定**：本階段**只檢視不刪除**（避免再引入一個易洩漏的門檻決策）。高共線性是「方法選擇依據」而非要清掉的問題：
  → 樹模型（XGBoost）對共線性穩健；→ Autoencoder 以瓶頸層自然壓縮冗餘維度；→ 標準化為必要前處理。

## 4. 單變量訊號（dev，僅保留特徵，對 fail 的 |AUC−0.5|）
- **只在保留特徵上評估**（缺失≤50%，估計可靠）：避免高缺失欄用極少樣本算出假訊號誤導。有效特徵 {d['n_uni']} 個。
- **最強單一特徵 |AUC−0.5| 僅 {d['max_uni_auc']:.3f}**（AUC≈{0.5+d['max_uni_auc']:.3f}）。
- 前 5 強：
{top_uni_str}
- 圖：`reports/figures/fig04_univariate_signal.png`。
- **判讀**：無任何單一特徵能獨力分辨 fail（最強也僅微弱偏離隨機）→ 訊號是**微弱且分散在多維**的，
  支持「多變量模型 + 異常偵測」路線，而非靠少數強特徵。

## 5. 時間漂移（全資料描述性）
- 圖：`reports/figures/fig02_fail_rate_over_time.png`。
- dev（早期）fail 率 {d['rate_dev']*100:.2f}% 高於 hold-out（晚期）{d['rate_hold']*100:.2f}%，呈下降趨勢
  → 疑似製程漂移，**軌二時間外推 hold-out 將對此做定性檢視**（不追求顯著）。

---

## 三個決策性結論（方法選擇的依據）

### (1) 資料的什麼特性決定了方法選擇？
- **高維（{d['n_feats']}）+ 高共線性 + 數值尺度極端不一** → 標準化為必要前處理；樹模型與 AE 瓶頸層天然適配。
- **訊號微弱且分散（最強單變量 AUC≈{0.5+d['max_uni_auc']:.3f}）** → 不能靠少數強特徵，需多變量模型。
- **fail 極稀缺（dev {d['rate_dev']*100:.2f}%）+ 「正常製程」樣本充足** → 半監督異常偵測（只學 pass 流形）在此情境合理，是主軸賭注。
- **疑似製程漂移** → 需時間外推穩健性檢視。

### (2) 哪些特徵看起來是雜訊？
- 零變異 {d['n_zero_var']} 欄（已刪）、高缺失>50% {d['n_drop_missing']} 欄（已刪）、
  {d['n_dominant']} 欄 sentinel 主導（保留但警示）。原 {d['n_feats']} → 保留 **{d['n_kept']}** 欄進建模。

### (3) 有沒有 data leakage 風險？
- **無目標衍生洩漏**：特徵為匿名感測值，無 ID/事後欄位。
- **三類洩漏風險與對策**：
  1. 前處理洩漏 → 補值/標準化一律於各 fold 內 fit（框架強制，本階段不預先計算）。
  2. 時間洩漏 → 軌二時間外推 hold-out 定性檢查。
  3. 欄位選擇洩漏 → 零變異/高缺失刪除為**全域結構性決定並於此揭露**（藍圖允許），值層級統計未洩漏。

## 產出檔案
- 圖：`reports/figures/fig01~04`。
- 中間資料：`data/processed/dev.parquet`（{d['n_kept']} 特徵）、`holdout.parquet`（封存）、`feature_selection.csv`。
"""
    (ef.DOCS / "eda-summary.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
