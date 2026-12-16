# -*- coding: utf-8 -*-
"""
Phase 5 — 壓力測試

包含：
  A. 時間外推 hold-out（軌二，**歷史留出集 392 筆**）：
     用全 dev 訓練、在 holdout 上各模型評估一次。定性穩健性檢查——戳製程漂移 / 時間洩漏，
     不追求顯著（holdout 僅 14 fail，CI 必寬）。因 dev/holdout 盛行率不同（7.66% vs 3.57%），
     一律報「PR-AUC 相對各自盛行率的 lift」以公平對照。
  B. 特徵消融：移除 XGBoost 最重要的 top-K 特徵後，重跑 dev CV，看 PR-AUC 退化多少
     → 證明結論不靠單一/少數特徵。

其餘壓力測試已於前階段完成、此處引用：
  - 多種子：軌一 5×5 的跨 repeat std（Phase 2/3 已報）即多種子穩健性。
  - 缺失門檻敏感度：50% vs 60% 門檻刪除同 24 欄（Phase 1 已證穩健）。
  - 成本比敏感度：r∈[1,50] 掃描（Phase 4 fig10）。

防洩漏：reuse Phase 2/3 的**同一份** fit_predict（importlib 載入，避免重複/漂移）；
        前處理只在 dev（訓練）fit、transform holdout；holdout 此前從未被任何階段讀取。

產出：fig11_time_holdout.png、fig12_feature_ablation.png、docs/experiment-tracking.md 實驗 6。
執行：.venv/Scripts/python src/07_stress_test.py
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FONT = "Microsoft JhengHei, sans-serif"

# reuse Phase 2/3 同一份 leak-safe 模型函式（檔名有數字前綴，用 importlib 載入）
m03 = importlib.import_module("03_supervised_xgb")
m05 = importlib.import_module("05_anomaly_detection")


def lift_over_base(y, score):
    """PR-AUC ÷ 盛行率（跨不同盛行率資料集公平對照的相對提升）。"""
    pr = ef.pr_auc(y, score)
    return pr, pr / y.mean()


def main() -> None:
    dev = pd.read_parquet(ef.DATA_PROC / "dev.parquet")
    hold = pd.read_parquet(ef.DATA_PROC / "holdout.parquet")
    feats = [c for c in dev.columns if c not in (ef.TIME_COL, ef.LABEL_COL, "y")]
    Xd, yd = dev[feats], dev["y"].to_numpy()
    Xh, yh = hold[feats], hold["y"].to_numpy()
    prev_d, prev_h = yd.mean(), yh.mean()
    print(f"[資料] dev {Xd.shape} 盛行率={prev_d:.4f} | holdout {Xh.shape} 盛行率={prev_h:.4f}")

    # dev CV 參考（軌一 OOF）
    oof = pd.read_parquet(ef.DATA_PROC / "oof_scores.parquet")
    dev_ref = {
        "XGBoost(監督式)": "score_xgb",
        "IsolationForest": "score_if",
        "Autoencoder(半監督)": "score_ae",
    }

    # ---- A. 時間外推 hold-out----
    fitters = {
        "XGBoost(監督式)": m03.xgb_fit_predict,
        "IsolationForest": m05.fit_predict_if,
        "Autoencoder(半監督)": m05.fit_predict_ae,
    }
    print("\n" + "=" * 70)
    print("A. 時間外推 hold-out（定性，14 fail，CI 寬；報相對盛行率 lift）")
    print("=" * 70)
    rowsA = []
    for name, fp in fitters.items():
        score_h = fp(Xd, yd, Xh)                       # 全 dev 訓練、holdout 預測
        pr_h, lift_h = lift_over_base(yh, score_h)
        pt, lo, hi = ef.bootstrap_ci(ef.pr_auc, yh, score_h, n_boot=1000)
        # dev CV 參考
        pr_d = ef.pr_auc(yd, oof[dev_ref[name]].to_numpy())
        lift_d = pr_d / prev_d
        rowsA.append(dict(name=name, pr_d=pr_d, lift_d=lift_d,
                          pr_h=pr_h, lift_h=lift_h, ci=(lo, hi)))
        print(f"  {name:<20} dev: PR-AUC={pr_d:.3f}(lift {lift_d:.2f}×) | "
              f"holdout: PR-AUC={pr_h:.3f}[{lo:.3f},{hi:.3f}](lift {lift_h:.2f}×)")

    # ---- B. 特徵消融：移除 XGBoost top-K 重要特徵 ----
    spw = (len(yd) - yd.sum()) / max(int(yd.sum()), 1)
    full_clf = XGBClassifier(scale_pos_weight=spw, **m03.XGB_PARAMS).fit(Xd, yd)
    imp = pd.Series(full_clf.feature_importances_, index=feats).sort_values(ascending=False)
    topk = 10
    drop_feats = imp.head(topk).index.tolist()
    feats_ablate = [c for c in feats if c not in drop_feats]

    print(f"\nB. 特徵消融：移除 XGBoost top-{topk} 重要特徵 {drop_feats}")
    oof_full = ef.cv_oof_scores(Xd, yd, m03.xgb_fit_predict,
                                n_splits=ef.CV_N_SPLITS, n_repeats=ef.CV_N_REPEATS, seed=ef.SEED)
    pr_full = ef.summarize_oof(yd, oof_full)["pr_auc"]["point"]
    oof_abl = ef.cv_oof_scores(Xd[feats_ablate], yd, m03.xgb_fit_predict,
                               n_splits=ef.CV_N_SPLITS, n_repeats=ef.CV_N_REPEATS, seed=ef.SEED)
    pr_abl = ef.summarize_oof(yd, oof_abl)["pr_auc"]["point"]
    degr = (pr_full - pr_abl) / pr_full * 100
    print(f"   全特徵 PR-AUC={pr_full:.4f} → 移除 top-{topk} 後={pr_abl:.4f}"
          f"（退化 {degr:.1f}%）")

    make_figures(rowsA, prev_h, pr_full, pr_abl, topk)
    write_experiment(rowsA, prev_d, prev_h, pr_full, pr_abl, degr, topk, drop_feats)
    print("\n[完成] 已 append docs/experiment-tracking.md 實驗 6")


def make_figures(rowsA, prev_h, pr_full, pr_abl, topk):
    # fig11：dev vs holdout 的 lift（相對盛行率）
    names = [r["name"] for r in rowsA]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="dev CV（lift）", x=names, y=[r["lift_d"] for r in rowsA]))
    fig.add_trace(go.Bar(name="時間外推 holdout（lift）", x=names, y=[r["lift_h"] for r in rowsA]))
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="隨機 lift=1")
    fig.update_layout(title="壓力測試 A：dev CV vs 時間外推 holdout（PR-AUC 相對各自盛行率 lift）",
                      yaxis_title="lift（PR-AUC ÷ 盛行率）", barmode="group",
                      font=dict(family=FONT, size=13), template="plotly_white")
    ef.safe_write_image(fig, ef.FIGURES / "fig11_time_holdout.png")

    # fig12：特徵消融
    fig2 = go.Figure(go.Bar(x=[f"全特徵", f"移除 top-{topk}"], y=[pr_full, pr_abl],
                            text=[f"{pr_full:.3f}", f"{pr_abl:.3f}"], textposition="outside"))
    fig2.update_layout(title=f"壓力測試 B：移除 XGBoost top-{topk} 重要特徵後 PR-AUC",
                       yaxis_title="dev CV PR-AUC",
                       font=dict(family=FONT, size=13), template="plotly_white")
    ef.safe_write_image(fig2, ef.FIGURES / "fig12_feature_ablation.png")
    print("  圖：fig11_time_holdout.png、fig12_feature_ablation.png")


def write_experiment(rowsA, prev_d, prev_h, pr_full, pr_abl, degr, topk, drop_feats):
    rowsA_md = "\n".join(
        f"| {r['name']} | {r['pr_d']:.3f}（{r['lift_d']:.2f}×） | "
        f"{r['pr_h']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]（{r['lift_h']:.2f}×） |"
        for r in rowsA
    )
    block = f"""
---

## 實驗 6：壓力測試 — Phase 5

### A. 時間外推 hold-out（軌二，歷史留出集 392 筆，14 fail）
- **定位**：定性穩健性檢查，**不追求顯著**（14 fail → CI 必寬）。dev/holdout 盛行率不同
  （{prev_d*100:.2f}% vs {prev_h*100:.2f}%），故報「PR-AUC 相對各自盛行率的 lift」公平對照。

| 模型 | dev CV：PR-AUC（lift） | 時間外推 holdout：PR-AUC [95% CI]（lift） |
|---|---|---|
{rowsA_md}

- 時間外推只有 14 筆瑕疵，各模型的 AP 與盛行率之比變動方向不同，無法排除偶然波動。

### B. 探索性特徵消融
- 移除 XGBoost top-{topk} 重要特徵後重跑 dev CV：
  全特徵 PR-AUC={pr_full:.4f} → 移除後={pr_abl:.4f}（**退化 {degr:.1f}%**）。
- 移除的特徵：{drop_feats}
- 移除的欄位依全開發集的重要度選定，結果僅供探索。

### C-E. 引用前階段壓力測試
- **多種子穩健性**：軌一 5×5 的跨 repeat std 即多種子證據（Phase 2/3：XGBoost PR-AUC repeat std≈0.010）。
- **缺失門檻敏感度**：50% vs 60% 刪除門檻同 24 欄（Phase 1），結論不隨門檻變。
- 敏感度分析只展示假設成本比改變時，最佳門檻如何變動。

各檢查分別回答不同問題，無法證明開發集的相對 AP 或成本優勢能延續到新批次。
"""
    with (ef.DOCS / "experiment-tracking.md").open("a", encoding="utf-8") as f:
        f.write(block)


if __name__ == "__main__":
    main()
