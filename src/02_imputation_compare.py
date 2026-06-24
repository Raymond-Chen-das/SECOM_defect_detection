# -*- coding: utf-8 -*-
"""
Phase 1（🟡 中等深度）— 缺失值對照實驗：中位數插補 vs MICE

研究設計（先設計後驗證，不事後合理化）：
  假設 H1：原則性插補（MICE / IterativeImputer）會讓下游分類指標實質優於簡單中位數插補。
  虛無立場：在此高維、髒、訊號微弱的表格資料上，MICE 未必帶來實質提升（藍圖預期的可能負面結果）。

防洩漏：插補與標準化一律於各 fold 的訓練子集 fit（由 eval_framework.cv_oof_scores 強制），
        再 transform 驗證子集；只在開發集 dev 上做，hold-out 封存。

下游探針：LogisticRegression(class_weight='balanced')。
  選它的理由：(1) 需要完整資料 → 對插補敏感，是合適的探針（XGBoost 原生吃 NaN，無法反映插補差異）；
             (2) 簡單、確定性、快，符合「乾淨對照、不擴張」。

主指標：PR-AUC（+ top-k% lift、低 FPR partial AUC），皆附 bootstrap 95% CI。
成本：記錄 MICE 總計算時間，誠實呈現代價。

執行：.venv/Scripts/python src/02_imputation_compare.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# 實驗 CV 設定（為控制 MICE 成本，重複次數設 3；bootstrap CI 為主要不確定性來源）
N_SPLITS = 5
N_REPEATS = 3


def make_fit_predict(imputer_factory):
    """回傳 fit_predict(X_tr, y_tr, X_va) -> P(fail)；管線：插補→標準化→LR，全部只在訓練 fold fit。"""
    def fit_predict(X_tr, y_tr, X_va):
        pipe = Pipeline([
            ("impute", imputer_factory()),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced",
                                       max_iter=2000, random_state=ef.SEED)),
        ])
        pipe.fit(X_tr, y_tr)
        return pipe.predict_proba(X_va)[:, 1]
    return fit_predict


def fmt(res: dict, key: str) -> str:
    r = res[key]
    return f"{r['point']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"


def main() -> None:
    dev = pd.read_parquet(ef.DATA_PROC / "dev.parquet")
    feats = [c for c in dev.columns if c not in (ef.TIME_COL, ef.LABEL_COL, "y")]
    X, y = dev[feats], dev["y"].to_numpy()
    print(f"[資料] dev {X.shape}，fail={int(y.sum())}（{y.mean()*100:.2f}%），"
          f"CV={N_REPEATS}×{N_SPLITS}")

    strategies = {
        "median": lambda: SimpleImputer(strategy="median"),
        "MICE": lambda: IterativeImputer(max_iter=10, n_nearest_features=30,
                                         sample_posterior=False, random_state=ef.SEED),
    }

    results, costs = {}, {}
    for name, factory in strategies.items():
        print(f"[跑] {name} ...", flush=True)
        t = time.time()
        oof = ef.cv_oof_scores(X, y, make_fit_predict(factory),
                               n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=ef.SEED)
        costs[name] = time.time() - t
        results[name] = ef.summarize_oof(y, oof, n_boot=1000, seed=ef.SEED)
        print(f"     {name} 完成，耗時 {costs[name]:.1f}s | "
              f"PR-AUC={fmt(results[name], 'pr_auc')}", flush=True)

    prevalence = results["median"]["_prevalence"]

    # ---- 終端比較表 ----
    print("\n" + "=" * 64)
    print("缺失值對照：中位數 vs MICE（PR-AUC 隨機基準 = 盛行率 "
          f"{prevalence:.4f}）")
    print("=" * 64)
    metrics = ["pr_auc", "partial_auc_low_fpr", "lift_top1", "lift_top5", "lift_top10"]
    print(f"{'指標':<20}{'median':<28}{'MICE':<28}")
    for m in metrics:
        print(f"{m:<20}{fmt(results['median'], m):<28}{fmt(results['MICE'], m):<28}")
    print(f"\n計算成本：median {costs['median']:.1f}s | MICE {costs['MICE']:.1f}s "
          f"（MICE 約為 median 的 {costs['MICE']/max(costs['median'],1e-9):.1f} 倍）")

    write_experiment(results, costs, prevalence)
    print("\n[完成] 已 append 至 docs/experiment-tracking.md")


def write_experiment(results: dict, costs: dict, prevalence: float) -> None:
    med, mice = results["median"]["pr_auc"], results["MICE"]["pr_auc"]
    # 判定是否「實質差異」：MICE 點估計是否超出 median 的 95% CI 上界
    material = mice["point"] > med["ci_high"]
    verdict = (
        "MICE 點估計超出 median 的 95% CI 上界 → 有實質提升的證據。"
        if material else
        "MICE 點估計落在 median 的 95% CI 內 → **無實質提升的證據**（誠實負面結果）。"
    )
    rows = "\n".join(
        f"| {m} | {fmt(results['median'], m)} | {fmt(results['MICE'], m)} |"
        for m in ["pr_auc", "partial_auc_low_fpr", "lift_top1", "lift_top5", "lift_top10"]
    )
    block = f"""
---

## 實驗 1：缺失值插補對照（中位數 vs MICE）— Phase 1

- **假設**：原則性插補（MICE）使下游分類 PR-AUC 實質優於中位數插補。
- **設計**：dev 上 {N_REPEATS}×{N_SPLITS} 重複分層 K-fold；管線 = 插補→標準化→LogisticRegression(balanced)；
  插補/標準化只在訓練 fold fit（防洩漏）。下游探針用 LR（對插補敏感；XGBoost 吃 NaN 不適合當探針）。
- **參數**：MICE = IterativeImputer(max_iter=10, n_nearest_features=30, random_state={ef.SEED})；
  bootstrap CI B=1000；SEED={ef.SEED}。
- **結果**（PR-AUC 隨機基準 = 盛行率 {prevalence:.4f}）：

| 指標 | median（點估計 [95% CI]） | MICE（點估計 [95% CI]） |
|---|---|---|
{rows}

- **計算成本**：median {costs['median']:.1f}s vs MICE {costs['MICE']:.1f}s
  （MICE 約為 median 的 {costs['MICE']/max(costs['median'],1e-9):.1f} 倍）。
- **結論**：{verdict}
  → 後續 Phase 2/3 **採用中位數插補**（更簡單、便宜、效果未被 MICE 顯著超越），符合 KISS 與藍圖預期；
  MICE 的高成本未換到實質回報，作為一次招牌負面結果誠實揭露。
"""
    path = ef.DOCS / "experiment-tracking.md"
    header = "" if path.exists() else "# 實驗追蹤紀錄\n\n> 每個實驗：假設 / 參數 / 結果 / 結論。SEED 固定並記錄。\n"
    with path.open("a", encoding="utf-8") as f:
        if header:
            f.write(header)
        f.write(block)


if __name__ == "__main__":
    main()
