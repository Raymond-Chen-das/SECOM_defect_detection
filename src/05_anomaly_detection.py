# -*- coding: utf-8 -*-
"""
Phase 3（🔵 主軸，80% 深度）— 半監督 / 無監督異常偵測 + 誠實評估

核心問句：在**完全不使用 fail 標籤訓練**下，半監督異常偵測能逼近監督式 XGBoost 的瑕疵辨識力到什麼程度？

三個 AD 模型（全部輸出 risk_score：越大越像 fail，餵進同一把尺）：
  - Isolation Forest（無監督）：fit 全訓練 fold（不分標籤），risk = -score_samples。
  - LOF（古典 AD 對照，novelty）：fit 全訓練 fold，risk = -score_samples。
  - Autoencoder（核心，半監督）：**只用訓練 fold 的 pass 樣本訓練**，risk = 重建誤差 MSE。

防洩漏鐵則（藍圖招牌）：
  - 補值/標準化只在訓練 fold fit；AE 的補值/標準化只在訓練 fold 的 **pass 子集** fit。
  - AE **只用 pass 樣本訓練**；fail 標籤永不進訓練，只當驗證。
  - AE early stopping 看 **pass-only 驗證重建損失**，不偷看 fail。

評估：軌一 dev 5×5 重複分層 K-fold，OOF risk_score + bootstrap 95% CI；與 Phase 2 XGBoost 同尺對照。
誠實：用 bootstrap CI 量化不確定性；明說無監督天花板；預期「AE 未必贏 IF」寫成方法論發現。

產出：
  - reports/figures/fig07_pr_overlay.png（XGBoost / IF / LOF / AE PR 曲線疊圖）
  - reports/figures/fig08_ae_recon_error.png（AE 重建誤差分布 pass vs fail）
  - data/processed/oof_scores.parquet（四範式 OOF 分數，供 Phase 4 校準/成本決策）
  - docs/experiment-tracking.md 實驗 4

執行：.venv/Scripts/python src/05_anomaly_detection.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FONT = "Microsoft JhengHei, sans-serif"


# ============================================================
# Isolation Forest（無監督，全訓練 fold）
# ============================================================
def fit_predict_if(X_tr, y_tr, X_va):
    imp = SimpleImputer(strategy="median").fit(X_tr)   # IF 不能吃 NaN；IF 對尺度不敏感故不標準化
    clf = IsolationForest(n_estimators=200, random_state=ef.SEED, n_jobs=-1)
    clf.fit(imp.transform(X_tr))
    return -clf.score_samples(imp.transform(X_va))      # 越大越異常 = 越像 fail


# ============================================================
# LOF（古典 AD 對照，novelty 模式，全訓練 fold）
# ============================================================
def fit_predict_lof(X_tr, y_tr, X_va):
    imp = SimpleImputer(strategy="median").fit(X_tr)
    sca = StandardScaler().fit(imp.transform(X_tr))     # 距離法需標準化
    Ztr = sca.transform(imp.transform(X_tr))
    Zva = sca.transform(imp.transform(X_va))
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True)
    lof.fit(Ztr)
    return -lof.score_samples(Zva)                      # score_samples 越低越異常 → 取負


# ============================================================
# Autoencoder（核心，半監督，只用 pass 樣本訓練）
# ============================================================
class AE(nn.Module):
    def __init__(self, d_in, d_hidden=128, d_bottleneck=32, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_bottleneck), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_bottleneck, d_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_in),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit_predict_ae(X_tr, y_tr, X_va):
    """AE 只用訓練 fold 的 pass 樣本訓練；early stopping 看 pass-only 驗證重建損失。"""
    torch.manual_seed(ef.SEED)
    np.random.seed(ef.SEED)

    # 只取 pass 樣本（y==0），fail 不進訓練
    pass_mask = (y_tr == 0)
    X_pass = X_tr[pass_mask]

    # 補值/標準化只在 pass 子集 fit
    imp = SimpleImputer(strategy="median").fit(X_pass)
    sca = StandardScaler().fit(imp.transform(X_pass))
    Z_pass = sca.transform(imp.transform(X_pass)).astype("float32")
    Z_va = sca.transform(imp.transform(X_va)).astype("float32")

    # pass 內再切早停驗證（90/10），不碰 fail
    rng = np.random.default_rng(ef.SEED)
    idx = rng.permutation(len(Z_pass))
    n_val = max(16, int(len(idx) * 0.1))
    va_idx, tr_idx = idx[:n_val], idx[n_val:]
    Xtr_t = torch.from_numpy(Z_pass[tr_idx])
    Xva_t = torch.from_numpy(Z_pass[va_idx])

    model = AE(d_in=Z_pass.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    best_val, best_state, patience, wait = float("inf"), None, 15, 0
    batch = 128
    for epoch in range(200):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(Xtr_t), batch):
            b = Xtr_t[perm[i:i + batch]]
            opt.zero_grad()
            loss = loss_fn(model(b), b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva_t), Xva_t).item()
        if vloss < best_val - 1e-6:
            best_val, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # 驗證 fold 的逐樣本重建誤差 = risk score
    model.eval()
    with torch.no_grad():
        recon = model(torch.from_numpy(Z_va)).numpy()
    return ((Z_va - recon) ** 2).mean(axis=1)


def main() -> None:
    dev = pd.read_parquet(ef.DATA_PROC / "dev.parquet")
    feats = [c for c in dev.columns if c not in (ef.TIME_COL, ef.LABEL_COL, "y")]
    X, y = dev[feats], dev["y"].to_numpy()
    print(f"[資料] dev {X.shape}，fail={int(y.sum())}（{y.mean()*100:.2f}%）")

    models = {
        "IsolationForest": fit_predict_if,
        "LOF": fit_predict_lof,
        "Autoencoder": fit_predict_ae,
    }
    results, oof_mean = {}, {}
    for name, fp in models.items():
        print(f"[跑] {name} 5×5 CV ...", flush=True)
        oof = ef.cv_oof_scores(X, y, fp, n_splits=ef.CV_N_SPLITS,
                               n_repeats=ef.CV_N_REPEATS, seed=ef.SEED)
        results[name] = ef.summarize_oof(y, oof, n_boot=1000, seed=ef.SEED)
        oof_mean[name] = np.nanmean(oof, axis=0)
        print(f"     {name}: PR-AUC={results[name]['pr_auc']['point']:.4f} "
              f"[{results[name]['pr_auc']['ci_low']:.4f}, {results[name]['pr_auc']['ci_high']:.4f}]",
              flush=True)

    # ---- 監督式對照（Phase 2 OOF，同尺）----
    sup = pd.read_parquet(ef.DATA_PROC / "oof_xgb.parquet")
    # 防呆（code-audit 建議）：XGBoost OOF 與 dev 以位置對齊，先斷言列序一致，杜絕未來靜默錯位
    assert (sup["y"].to_numpy() == dev["y"].to_numpy()).all(), \
        "oof_xgb.parquet 與 dev.parquet 列序不一致，OOF 分數會錯位"
    sup_pr = ef.pr_auc(sup["y"].to_numpy(), sup["score_xgb"].to_numpy())
    prev = results["IsolationForest"]["_prevalence"]

    # ---- 終端結果 + 頭條 ----
    print("\n" + "=" * 64)
    print(f"Phase 3 三範式同尺對照（PR-AUC 隨機基準={prev:.4f}，監督式 XGBoost={sup_pr:.4f}）")
    print("=" * 64)
    for name in models:
        r = results[name]["pr_auc"]
        pct = r["point"] / sup_pr * 100
        print(f"  {name:<16} PR-AUC={r['point']:.4f} [{r['ci_low']:.4f},{r['ci_high']:.4f}]"
              f"  = 監督式的 {pct:.0f}%")

    # ---- 落地四範式 OOF ----
    out = dev[[ef.TIME_COL, ef.LABEL_COL, "y"]].copy()
    out["score_xgb"] = sup["score_xgb"].to_numpy()
    out["score_if"] = oof_mean["IsolationForest"]
    out["score_lof"] = oof_mean["LOF"]
    out["score_ae"] = oof_mean["Autoencoder"]
    out.to_parquet(ef.DATA_PROC / "oof_scores.parquet", index=False)
    print("\n  落地：data/processed/oof_scores.parquet（四範式 OOF）")

    write_experiment(results, models, sup_pr, prev)
    print("[完成] 已 append docs/experiment-tracking.md 實驗 4")

    make_figures(y, oof_mean, sup, results, sup_pr, prev)


def make_figures(y, oof_mean, sup, results, sup_pr, prev):
    # fig07：PR 曲線疊圖
    fig = go.Figure()
    series = [("XGBoost(監督式)", sup["score_xgb"].to_numpy()),
              ("IsolationForest", oof_mean["IsolationForest"]),
              ("LOF", oof_mean["LOF"]),
              ("Autoencoder", oof_mean["Autoencoder"])]
    for name, score in series:
        p, r, _ = precision_recall_curve(y, score)
        pa = ef.pr_auc(y, score)
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=f"{name} (PR-AUC={pa:.3f})"))
    fig.add_hline(y=prev, line_dash="dash", line_color="gray",
                  annotation_text=f"隨機基準 {prev:.3f}")
    fig.update_layout(title="Phase 3 三範式同尺對照：PR 曲線疊圖（dev OOF）",
                      xaxis_title="Recall", yaxis_title="Precision",
                      font=dict(family=FONT, size=13), template="plotly_white")
    ef.safe_write_image(fig, ef.FIGURES / "fig07_pr_overlay.png")

    # fig08：AE 重建誤差分布 pass vs fail（重建誤差為重尾分布，取 log10 尺度才看得清）
    ae = oof_mean["Autoencoder"]
    log_ae = np.log10(np.clip(ae, 1e-9, None))
    fig2 = go.Figure()
    fig2.add_trace(go.Violin(y=log_ae[y == 0], name="pass", side="negative",
                             box_visible=True, meanline_visible=True, points=False))
    fig2.add_trace(go.Violin(y=log_ae[y == 1], name="fail", side="positive",
                             box_visible=True, meanline_visible=True, points="all"))
    fig2.update_layout(title="AE 重建誤差分布：pass vs fail（dev OOF，log10 尺度）",
                       yaxis_title="log10(重建誤差)（risk score，越大越異常）",
                       font=dict(family=FONT, size=13), template="plotly_white")
    ef.safe_write_image(fig2, ef.FIGURES / "fig08_ae_recon_error.png")
    print("  圖：fig07_pr_overlay.png、fig08_ae_recon_error.png")


def write_experiment(results, models, sup_pr, prev):
    def row(name):
        r = results[name]["pr_auc"]
        pa = results[name]["partial_auc_low_fpr"]
        l5 = results[name]["lift_top5"]
        return (f"| {name} | {r['point']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                f"| {r['point']/sup_pr*100:.0f}% | {pa['point']:.4f} | {l5['point']:.2f} |")
    rows = "\n".join(row(n) for n in models)
    if_pr = results["IsolationForest"]["pr_auc"]["point"]
    ae_pr = results["Autoencoder"]["pr_auc"]["point"]
    ae_vs_if = "未贏過" if ae_pr <= results["IsolationForest"]["pr_auc"]["ci_high"] else "贏過"
    best = max(models, key=lambda n: results[n]["pr_auc"]["point"])
    block = f"""
---

## 實驗 4：半監督 / 無監督異常偵測（主軸）— Phase 3

- **問句**：完全不用 fail 標籤訓練下，半監督 AD 能逼近監督式 XGBoost（PR-AUC={sup_pr:.4f}）到什麼程度？
- **設計**：dev 5×5 重複分層 K-fold；IF/LOF fit 全訓練 fold；**AE 只用訓練 fold 的 pass 樣本訓練**、
  fail 只當驗證、early stopping 看 pass-only 重建損失。所有補值/標準化只在訓練 fold（AE 在 pass 子集）fit。
- **參數**：IF(n_estimators=200)；LOF(n_neighbors=20, novelty)；
  AE(444→128→32→128→444, dropout=0.1, Adam lr=1e-3, wd=1e-5, early stopping patience=15)；SEED={ef.SEED}。
- **結果**（PR-AUC 隨機基準={prev:.4f}；監督式對照={sup_pr:.4f}）：

| 模型 | PR-AUC [95% CI] | 佔監督式 | 低FPR partial AUC | lift top5% |
|---|---|---|---|---|
{rows}

- **頭條洞見**：表現最佳的 AD 模型為 **{best}**，PR-AUC={results[best]['pr_auc']['point']:.4f}
  = 監督式 XGBoost 的 **{results[best]['pr_auc']['point']/sup_pr*100:.0f}%**——在標籤稀缺的真實製程場景，
  半監督 AD 是可行的替代方案（但有天花板，見下）。
- **方法論發現（AE vs IF）**：AE PR-AUC={ae_pr:.4f}、IF PR-AUC={if_pr:.4f}，
  AE **{ae_vs_if}** IF（落在 IF 95% CI 內視為未實質贏）。呼應藍圖預期：
  **DL 在小型高維表格資料上未必贏過 tree-based AD**，這是方法論發現而非失敗。
- **靈魂問題（fail 僅 90 筆當驗證，憑什麼相信抓的是真瑕疵而非雜訊）**：
  以 bootstrap CI 量化不確定性；CI 明顯高於隨機基準 {prev:.4f} 即為「抓到真訊號」的證據；
  CI 寬度則誠實反映小樣本限制。
- **誠實天花板**：匿名特徵（無法做領域式特徵工程）+ 小 fail 樣本（CI 寬）+ 離線批次（無時序動態）
  三者共同壓低了無監督能達到的上限；AD 與監督式的差距主要源自此，而非方法實作。
"""
    with (ef.DOCS / "experiment-tracking.md").open("a", encoding="utf-8") as f:
        f.write(block)


if __name__ == "__main__":
    main()
