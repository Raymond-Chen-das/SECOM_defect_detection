# -*- coding: utf-8 -*-
"""
Phase 2 — 安全骨幹：監督式 XGBoost 基準線（⚪ 熟手快速）

角色定位：監督式「上限與對照組」。不是主秀，快速搭好即可（不做無底洞調參）。
讓主軸 Phase 3 能說出關鍵結論：「半監督 AD 在不用 fail 標籤訓練下，達到監督式 PR-AUC 的 __%」。

設計（沿用不平衡排序框架）：
  - scale_pos_weight = #neg/#pos，**在每個 fold 的訓練子集內計算**（防洩漏；用全資料算會洩漏標籤分布）。
  - **不預設 SMOTE**（藍圖明令）；XGBoost 原生處理 NaN，樹模型不需插補/標準化。
  - 輸出校準前機率 P(fail) → 直接當風險分數 → 餵進 Phase 0 統一指標。
  - 固定一組合理超參，不 grid search（藍圖：別把 XGBoost 調很久）。

評估：軌一 dev 上 RepeatedStratifiedKFold(5×5, seed=42)，OOF 風險分數 + bootstrap 95% CI。
對照：trivial baseline（全猜 pass）。

產出：
  - reports/figures/fig05_pr_curve_xgb.png（PR 曲線 vs 隨機基準）
  - data/processed/oof_xgb.parquet（OOF 風險分數，供 Phase 3 三範式對照）
  - docs/experiment-tracking.md 實驗 2

執行：.venv/Scripts/python src/03_supervised_xgb.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FONT = "Microsoft JhengHei, sans-serif"

# 固定一組合理超參（淺樹 + 正則化，因 dev 僅 90 fail 易過擬合；不做 grid search）
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    min_child_weight=1.0,
    tree_method="hist",
    eval_metric="aucpr",
    random_state=ef.SEED,
    n_jobs=-1,
)


def xgb_fit_predict(X_tr, y_tr, X_va):
    """fold 內：算 scale_pos_weight（只看訓練標籤）→ 訓練 XGBoost → 回傳 P(fail)。"""
    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)
    spw = n_neg / max(n_pos, 1)
    clf = XGBClassifier(scale_pos_weight=spw, **XGB_PARAMS)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_va)[:, 1]


def main() -> None:
    dev = pd.read_parquet(ef.DATA_PROC / "dev.parquet")
    feats = [c for c in dev.columns if c not in (ef.TIME_COL, ef.LABEL_COL, "y")]
    X, y = dev[feats], dev["y"].to_numpy()
    print(f"[資料] dev {X.shape}，fail={int(y.sum())}（{y.mean()*100:.2f}%）")

    # ---- 軌一 CV ----
    print("[跑] XGBoost 5×5 重複分層 K-fold ...", flush=True)
    oof = ef.cv_oof_scores(X, y, xgb_fit_predict,
                           n_splits=ef.CV_N_SPLITS, n_repeats=ef.CV_N_REPEATS, seed=ef.SEED)
    res = ef.summarize_oof(y, oof, n_boot=1000, seed=ef.SEED)
    mean_oof = np.nanmean(oof, axis=0)
    triv = ef.trivial_baseline(y)

    # ---- 終端結果 ----
    print("\n" + "=" * 60)
    print("Phase 2 監督式 XGBoost 基準（軌一 dev CV）")
    print("=" * 60)
    print(f"PR-AUC 隨機基準（盛行率）= {res['_prevalence']:.4f}")
    for m in ["pr_auc", "partial_auc_low_fpr", "lift_top1", "lift_top5", "lift_top10"]:
        r = res[m]
        print(f"  {m:<20} {r['point']:.4f}  CI[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
              f"  (跨 repeat std={r['repeat_std']:.4f})")
    print(f"\n  對照 trivial（全猜 pass）：accuracy={triv['accuracy_all_pass']:.4f} "
          f"但 fail recall={triv['recall_fail_all_pass']:.0f}、PR-AUC={triv['pr_auc_random']:.4f}")
    print(f"  → XGBoost PR-AUC {res['pr_auc']['point']:.4f} 是隨機基準的 "
          f"{res['pr_auc']['point']/res['_prevalence']:.1f} 倍")

    # ---- 先落地關鍵產出（OOF + 實驗紀錄），確保不被非關鍵的圖輸出拖垮 ----
    out = dev[[ef.TIME_COL, ef.LABEL_COL, "y"]].copy()
    out["score_xgb"] = mean_oof
    out.to_parquet(ef.DATA_PROC / "oof_xgb.parquet", index=False)
    print(f"  落地：data/processed/oof_xgb.parquet（OOF 風險分數）")
    write_experiment(res, triv)
    print("[完成] 已 append docs/experiment-tracking.md 實驗 2")

    # ---- 圖：PR 曲線（mean OOF），非關鍵、失敗不崩潰 ----
    prec, rec, _ = precision_recall_curve(y, mean_oof)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                             name=f"XGBoost (PR-AUC={res['pr_auc']['point']:.3f})"))
    fig.add_hline(y=res["_prevalence"], line_dash="dash", line_color="gray",
                  annotation_text=f"隨機基準 {res['_prevalence']:.3f}")
    fig.update_layout(title="Phase 2 監督式 XGBoost：PR 曲線（dev OOF）",
                      xaxis_title="Recall（抓到的 fail 比例）",
                      yaxis_title="Precision（攔截中真為 fail 比例）",
                      font=dict(family=FONT, size=13), template="plotly_white")
    if ef.safe_write_image(fig, ef.FIGURES / "fig05_pr_curve_xgb.png"):
        print("  圖：reports/figures/fig05_pr_curve_xgb.png")


def write_experiment(res: dict, triv: dict) -> None:
    def line(m):
        r = res[m]
        return f"| {m} | {r['point']:.4f} | [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {r['repeat_std']:.4f} |"
    rows = "\n".join(line(m) for m in
                     ["pr_auc", "partial_auc_low_fpr", "lift_top1", "lift_top5", "lift_top10"])
    prev = res["_prevalence"]
    block = f"""
---

## 實驗 2：監督式 XGBoost 基準線 — Phase 2

- **角色**：監督式上限與對照組（非主秀）。建立後供 Phase 3 半監督 AD 對照。
- **設計**：dev 上 {ef.CV_N_REPEATS}×{ef.CV_N_SPLITS} 重複分層 K-fold；scale_pos_weight **於每 fold 訓練子集內計算**（防洩漏）；
  **不預設 SMOTE**；XGBoost 原生處理 NaN（樹模型不需插補/標準化）。
- **超參（固定，不 grid search）**：{XGB_PARAMS}
- **結果**（PR-AUC 隨機基準 = 盛行率 {prev:.4f}）：

| 指標 | 點估計 | 95% CI（bootstrap） | 跨 repeat std |
|---|---|---|---|
{rows}

- **對照 trivial baseline（全猜 pass）**：accuracy {triv['accuracy_all_pass']:.4f}（看似很高）
  但 fail recall = {triv['recall_fail_all_pass']:.0f}、PR-AUC = {triv['pr_auc_random']:.4f}（= 盛行率）。
  → 戳破 accuracy 假象：XGBoost PR-AUC {res['pr_auc']['point']:.4f} 是隨機基準的
  **{res['pr_auc']['point']/prev:.1f} 倍**，才是有意義的辨識力。
- **結論**：監督式可達 PR-AUC {res['pr_auc']['point']:.4f}，作為 Phase 3 半監督 AD 的對照上限。
  此分數為「校準前機率」直接當風險排序；機率校準與成本敏感門檻留待 Phase 4。
"""
    with (ef.DOCS / "experiment-tracking.md").open("a", encoding="utf-8") as f:
        f.write(block)


if __name__ == "__main__":
    main()
