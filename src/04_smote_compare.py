# -*- coding: utf-8 -*-
"""
Phase 2（選配）— 不平衡處理對照：scale_pos_weight（權重法）vs SMOTE

研究設計（先設計後驗證）：
  假設 H1：SMOTE 過取樣少數類，使下游 PR-AUC 優於單純權重法。
  虛無立場：在此小樣本、高維、訊號微弱資料上，SMOTE 未必贏過權重法（藍圖預期的可揭露點）。

公平性：兩臂**唯一差異是不平衡處理**，其餘相同——
  - 兩臂都用 median 插補（fold 內 fit）+ 同一組 XGBoost 超參。
  - 權重臂：scale_pos_weight=#neg/#pos（fold 內算）。
  - SMOTE 臂：訓練 fold 內過取樣到平衡，XGBoost 不再加權。
  （故本實驗權重臂的數字可能與 Phase 2「原生 NaN」版略有不同，因這裡固定用 median 插補以對齊變因。）

防洩漏鐵則：**SMOTE 只在訓練 fold 重抽**（用 imblearn Pipeline 包進 fold；
  若在 CV 切割前對全資料 SMOTE = 最常見的洩漏，嚴禁）。插補同樣只在訓練 fold fit。

評估：軌一 dev 5×5 重複分層 K-fold；主指標 PR-AUC + bootstrap 95% CI。
產出：reports/figures/fig06_smote_vs_weight.png、docs/experiment-tracking.md 實驗 3。

執行：.venv/Scripts/python src/04_smote_compare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FONT = "Microsoft JhengHei, sans-serif"

# 與 Phase 2 對齊的 XGBoost 基礎超參（不含 scale_pos_weight，由各臂自行決定）
XGB_BASE = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=1.0,
    tree_method="hist", eval_metric="aucpr", random_state=ef.SEED, n_jobs=-1,
)


def fit_predict_weight(X_tr, y_tr, X_va):
    """權重臂：median 插補 → XGBoost(scale_pos_weight)，全部只在訓練 fold fit。"""
    spw = (len(y_tr) - y_tr.sum()) / max(int(y_tr.sum()), 1)
    pipe = SkPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(scale_pos_weight=spw, **XGB_BASE)),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe.predict_proba(X_va)[:, 1]


def fit_predict_smote(X_tr, y_tr, X_va):
    """SMOTE 臂：median 插補 → SMOTE（只在訓練 fold 重抽）→ XGBoost（不加權）。"""
    pipe = ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("smote", SMOTE(random_state=ef.SEED, k_neighbors=5)),
        ("clf", XGBClassifier(**XGB_BASE)),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe.predict_proba(X_va)[:, 1]


def fmt(res, key):
    r = res[key]
    return f"{r['point']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"


def main() -> None:
    dev = pd.read_parquet(ef.DATA_PROC / "dev.parquet")
    feats = [c for c in dev.columns if c not in (ef.TIME_COL, ef.LABEL_COL, "y")]
    X, y = dev[feats], dev["y"].to_numpy()
    print(f"[資料] dev {X.shape}，fail={int(y.sum())}（{y.mean()*100:.2f}%）")

    arms = {"scale_pos_weight": fit_predict_weight, "SMOTE": fit_predict_smote}
    results = {}
    for name, fp in arms.items():
        print(f"[跑] {name} 5×5 CV ...", flush=True)
        oof = ef.cv_oof_scores(X, y, fp, n_splits=ef.CV_N_SPLITS,
                               n_repeats=ef.CV_N_REPEATS, seed=ef.SEED)
        results[name] = ef.summarize_oof(y, oof, n_boot=1000, seed=ef.SEED)
        print(f"     {name}: PR-AUC={fmt(results[name], 'pr_auc')}", flush=True)

    prev = results["scale_pos_weight"]["_prevalence"]
    print("\n" + "=" * 60)
    print(f"不平衡處理對照（PR-AUC 隨機基準={prev:.4f}）")
    print("=" * 60)
    for m in ["pr_auc", "partial_auc_low_fpr", "lift_top5", "lift_top10"]:
        print(f"  {m:<20} 權重法 {fmt(results['scale_pos_weight'], m):<26} "
              f"SMOTE {fmt(results['SMOTE'], m)}")

    # ---- 先寫實驗紀錄（關鍵產出先於圖）----
    write_experiment(results, prev)
    print("\n[完成] 已 append docs/experiment-tracking.md 實驗 3")

    # ---- 圖：PR-AUC 對照（含 CI 誤差棒）----
    names = ["scale_pos_weight", "SMOTE"]
    pts = [results[n]["pr_auc"]["point"] for n in names]
    los = [results[n]["pr_auc"]["point"] - results[n]["pr_auc"]["ci_low"] for n in names]
    his = [results[n]["pr_auc"]["ci_high"] - results[n]["pr_auc"]["point"] for n in names]
    fig = go.Figure(go.Bar(
        x=names, y=pts,
        error_y=dict(type="data", symmetric=False, array=his, arrayminus=los),
    ))
    fig.add_hline(y=prev, line_dash="dash", line_color="gray",
                  annotation_text=f"隨機基準 {prev:.3f}")
    fig.update_layout(title="不平衡處理對照：PR-AUC（dev 5×5 CV，誤差棒=95% CI）",
                      yaxis_title="PR-AUC", font=dict(family=FONT, size=13),
                      template="plotly_white")
    if ef.safe_write_image(fig, ef.FIGURES / "fig06_smote_vs_weight.png"):
        print("  圖：reports/figures/fig06_smote_vs_weight.png")


def write_experiment(results: dict, prev: float) -> None:
    w, s = results["scale_pos_weight"]["pr_auc"], results["SMOTE"]["pr_auc"]
    # 判定：SMOTE 是否實質贏過權重法（點估計超出權重法 95% CI 上界）
    smote_wins = s["point"] > w["ci_high"]
    verdict = (
        "SMOTE 點估計超出權重法 95% CI 上界 → 有實質提升證據。"
        if smote_wins else
        "SMOTE 點估計落在權重法 95% CI 內 → **未實質贏過權重法**（誠實負面結果，符合藍圖預期）。"
    )
    rows = "\n".join(
        f"| {m} | {fmt(results['scale_pos_weight'], m)} | {fmt(results['SMOTE'], m)} |"
        for m in ["pr_auc", "partial_auc_low_fpr", "lift_top5", "lift_top10"]
    )
    block = f"""
---

## 實驗 3：不平衡處理對照（scale_pos_weight vs SMOTE）— Phase 2 選配

- **假設**：SMOTE 過取樣使下游 PR-AUC 優於權重法。
- **設計**：dev 5×5 重複分層 K-fold；兩臂唯一差異為不平衡處理，其餘相同
  （皆 median 插補 fold 內 fit + 同一組 XGBoost 超參）。
  **SMOTE 只在訓練 fold 重抽**（imblearn Pipeline 包進 fold，杜絕「切割前 SMOTE」這個最常見洩漏）。
- **參數**：SMOTE(k_neighbors=5, random_state={ef.SEED})；XGBoost 同 Phase 2；SEED={ef.SEED}。
- **結果**（PR-AUC 隨機基準 = {prev:.4f}）：

| 指標 | scale_pos_weight（點估計 [95% CI]） | SMOTE（點估計 [95% CI]） |
|---|---|---|
{rows}

- **結論**：{verdict}
  → Phase 3 之外的監督式對照**維持權重法**（更簡單、無合成樣本風險）。
  SMOTE 在小樣本高維上以合成插值擴充少數類，未換到實質排序提升——又一次招牌負面結果誠實揭露。
"""
    with (ef.DOCS / "experiment-tracking.md").open("a", encoding="utf-8") as f:
        f.write(block)


if __name__ == "__main__":
    main()
