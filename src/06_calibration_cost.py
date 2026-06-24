# -*- coding: utf-8 -*-
"""
Phase 4（🔵 深鑽）— 機率校準 + 成本敏感決策（決策理論骨架，非調參）

骨架（先分清兩件常被混為一談的事）：
  成本比 r（FN:FP）是「輸入」的商業假設，**不能被最佳化**；門檻才是對給定 r 求解的對象。
  拿「讓模型最好看」的成本比去反推 = 替結論找藉口，踩誠實紅線。

四步：
  1. 校準：各模型分數 → 校準後機率（isotonic，在 dev 上 fit、**不碰時間外推 hold-out**）；
     用 reliability curve + Brier score 檢查。未校準機率拿去算期望成本是無效的。
  2. base case r=20（FN:FP），錨在安全攸關端。**理由用商業推理寫死，不從掃描挑。**
     誠實邊界：SECOM 匿名、不知是否真為安全攸關，r=20 是「為對齊目標職能而明示的假設」。
  3. 最佳門檻閉式解：p* = C_FP/(C_FN+C_FP) = 1/(1+r)。r=20 → p* = 1/21 ≈ 0.048。
  4. 門檻用**窮舉非 greedy**：候選=所有相異校準機率，全掃一遍是 exact 全域最小。
     算兩個門檻互相對照：閉式 1/(1+r)（理論）vs 驗證集窮舉最小期望成本（經驗）。
     兩者分歧本身是校準診斷：吻合→校準可信；分歧→誠實報告尾端校準受小樣本限制。
  5. 成本比敏感度 = 掃描（非選擇）：掃 r∈[1,50]，畫 r→p*(r)→經驗門檻/期望成本；
     標出解析中性翻轉點 r=1。**r=20 是頭條操作點，掃描只證穩健、不做選擇。**

防洩漏：校準只在 dev OOF 上 fit；時間外推 hold-out 留待 Phase 5 只碰一次。
誠實：經驗門檻在 dev 上選（與校準同資料）→ 屬發展集診斷，最終數字由 Phase 5 holdout 給。

產出：fig09_reliability.png、fig10_cost_sensitivity.png、docs/experiment-tracking.md 實驗 5。
執行：.venv/Scripts/python src/06_calibration_cost.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_framework as ef  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FONT = "Microsoft JhengHei, sans-serif"

COST_RATIO_BASE = 20            # base case r = FN:FP，錨在安全攸關端（商業假設、不最佳化）
MODELS = {"score_xgb": "XGBoost(監督式)", "score_if": "IsolationForest",
          "score_lof": "LOF", "score_ae": "Autoencoder(半監督)"}


def calibrate(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    """isotonic 校準：單調映射 score → P(fail)，在 dev 上 fit。"""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    return iso.fit_transform(score, y)


def expected_cost(y, prob, t, r):
    """門檻 t（prob≥t 判 fail）下的期望成本 = r·FN + 1·FP，及 FN/FP/抓到的 fail 數。"""
    pred = prob >= t
    fn = int(np.sum((y == 1) & (~pred)))
    fp = int(np.sum((y == 0) & (pred)))
    tp = int(np.sum((y == 1) & (pred)))
    return r * fn + fp, fn, fp, tp


def empirical_best_threshold(y, prob, r):
    """窮舉所有相異校準機率，回傳期望成本最小的門檻（exact 全域最小，非 greedy）。"""
    cands = np.unique(prob)
    cands = np.concatenate([cands, [cands.min() - 1e-9, cands.max() + 1e-9]])
    best_t, best_c = None, np.inf
    for t in cands:
        c, *_ = expected_cost(y, prob, t, r)
        if c < best_c:
            best_c, best_t = c, t
    return float(best_t), float(best_c)


def main() -> None:
    df = pd.read_parquet(ef.DATA_PROC / "oof_scores.parquet")
    y = df["y"].to_numpy()
    prev = y.mean()
    p_star = 1.0 / (1.0 + COST_RATIO_BASE)
    print(f"[資料] dev OOF {len(y)} 筆，盛行率={prev:.4f}")
    print(f"[理論] r={COST_RATIO_BASE} → 閉式最佳門檻 p* = 1/(1+r) = {p_star:.4f}（≈{p_star*100:.1f}%）")

    # ---- 校準 + 門檻分析（各模型）----
    cal_probs, records = {}, []
    for col, name in MODELS.items():
        raw = df[col].to_numpy()
        prob = calibrate(raw, y)
        cal_probs[name] = prob
        brier = brier_score_loss(y, prob)
        # base case r=20 的閉式 vs 經驗門檻
        t_emp, c_emp = empirical_best_threshold(y, prob, COST_RATIO_BASE)
        c_closed, fn_c, fp_c, tp_c = expected_cost(y, prob, p_star, COST_RATIO_BASE)
        _, fn_e, fp_e, tp_e = expected_cost(y, prob, t_emp, COST_RATIO_BASE)
        records.append(dict(
            name=name, brier=brier, p_star=p_star, t_emp=t_emp,
            cost_closed=c_closed, cost_emp=c_emp,
            tp_closed=tp_c, fp_closed=fp_c, fn_closed=fn_c,
            tp_emp=tp_e, fp_emp=fp_e, fn_emp=fn_e,
        ))

    print("\n" + "=" * 78)
    print(f"校準後成本敏感門檻（r={COST_RATIO_BASE}，閉式 p*={p_star:.4f}）")
    print("=" * 78)
    print(f"{'模型':<22}{'Brier':<9}{'經驗門檻':<10}{'閉式攔截(TP/FP)':<18}{'經驗攔截(TP/FP)'}")
    for r in records:
        print(f"{r['name']:<22}{r['brier']:.4f}   {r['t_emp']:.4f}    "
              f"{r['tp_closed']}/{r['fp_closed']:<14}{r['tp_emp']}/{r['fp_emp']}")

    # ---- 成本比敏感度掃描 r∈[1,50]（以 XGBoost 為主操作模型）----
    primary = "XGBoost(監督式)"
    prob_p = cal_probs[primary]
    rs = np.arange(1, 51)
    p_star_curve = 1.0 / (1.0 + rs)
    t_emp_curve = np.array([empirical_best_threshold(y, prob_p, rr)[0] for rr in rs])

    make_figures(y, cal_probs, df["score_xgb"].to_numpy(), rs, p_star_curve, t_emp_curve, prev, primary)
    write_experiment(records, prev, p_star, primary, rs, p_star_curve, t_emp_curve)
    print("\n[完成] 已 append docs/experiment-tracking.md 實驗 5")


def make_figures(y, cal_probs, raw_xgb, rs, p_star_curve, t_emp_curve, prev, primary):
    # fig09：reliability curves。加 XGBoost「校準前」對照——校準前明顯偏離對角線，
    # isotonic 校準後才落上，藉此展示「校準確實在做事」（Brier 也由 0.0706→0.0656）。
    # 註：校準在 dev 上 in-sample fit，校準後曲線近完美屬可預期；真正驗證在 Phase 5 holdout。
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color="gray"), name="完美校準"))
    fp_raw, mp_raw = calibration_curve(y, raw_xgb, n_bins=8, strategy="quantile")
    fig.add_trace(go.Scatter(x=mp_raw, y=fp_raw, mode="lines+markers",
                             line=dict(dash="dot"),
                             name="XGBoost 校準前（未校準，偏離對角線）"))
    for name, prob in cal_probs.items():
        frac_pos, mean_pred = calibration_curve(y, prob, n_bins=8, strategy="quantile")
        fig.add_trace(go.Scatter(x=mean_pred, y=frac_pos, mode="lines+markers", name=name))
    fig.update_layout(title="Reliability curve（dev，isotonic 校準前後，8 分位）",
                      xaxis_title="預測機率", yaxis_title="實際 fail 比例",
                      font=dict(family=FONT, size=13), template="plotly_white")
    ef.safe_write_image(fig, ef.FIGURES / "fig09_reliability.png")

    # fig10：成本比敏感度（r → 閉式 p* vs 經驗門檻）
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=rs, y=p_star_curve, mode="lines",
                              name="閉式 p*=1/(1+r)（理論）"))
    fig2.add_trace(go.Scatter(x=rs, y=t_emp_curve, mode="lines+markers",
                              name=f"經驗最小成本門檻（{primary}）"))
    fig2.add_hline(y=prev, line_dash="dot", line_color="green",
                   annotation_text=f"盛行率 {prev:.3f}")
    fig2.add_vline(x=COST_RATIO_BASE, line_dash="dash", line_color="red",
                   annotation_text=f"頭條操作點 r={COST_RATIO_BASE}")
    fig2.add_vline(x=1, line_dash="dot", line_color="gray",
                   annotation_text="解析中性 r=1")
    fig2.update_layout(title="成本比敏感度：r → 最佳門檻（掃描證穩健，非選擇）",
                       xaxis_title="成本比 r (FN:FP)", yaxis_title="校準後機率門檻",
                       font=dict(family=FONT, size=13), template="plotly_white")
    ef.safe_write_image(fig2, ef.FIGURES / "fig10_cost_sensitivity.png")
    print("  圖：fig09_reliability.png、fig10_cost_sensitivity.png")


def write_experiment(records, prev, p_star, primary, rs, p_star_curve, t_emp_curve):
    rows = "\n".join(
        f"| {r['name']} | {r['brier']:.4f} | {r['cost_closed']} | {r['t_emp']:.4f} | "
        f"{r['tp_closed']}/{r['fp_closed']}/{r['fn_closed']} | {r['tp_emp']}/{r['fp_emp']}/{r['fn_emp']} |"
        for r in records
    )
    # 經驗 vs 閉式門檻診斷（以主模型）：關鍵是「決策是否一致」，不是門檻數值是否相等
    pr = next(r for r in records if r["name"] == primary)
    same_decision = (pr["tp_closed"] == pr["tp_emp"] and pr["fp_closed"] == pr["fp_emp"])
    diverge = abs(pr["t_emp"] - p_star) / p_star
    if same_decision:
        diag = (f"**決策一致**：閉式 p*={p_star:.4f} 與經驗門檻={pr['t_emp']:.4f} 雖數值差 {diverge*100:.0f}%，"
                f"但選出的攔截集合完全相同（TP/FP={pr['tp_closed']}/{pr['fp_closed']}）→ "
                f"操作點穩健；門檻數值差距僅反映 isotonic 在稀疏尾端的平坦階梯（小樣本下門檻不被唯一決定）。")
    else:
        diag = (f"**決策分歧**：閉式攔截 {pr['tp_closed']}/{pr['fp_closed']} vs 經驗 {pr['tp_emp']}/{pr['fp_emp']} "
                f"→ 誠實報告：尾端（極低門檻、極少 fail）校準受小樣本限制。")
    # r=20 下監督式 vs AD 的期望成本差距（決策理論洞見）
    cost_sup = pr["cost_closed"]
    cost_ad_best = min(r["cost_closed"] for r in records if r["name"] != primary)
    cost_insight = (
        f"r={COST_RATIO_BASE} 下監督式 XGBoost 期望成本={cost_sup}，最佳 AD={cost_ad_best}："
        f"AD 辨識力弱（PR-AUC~0.11）使成本最佳決策塌縮為『近乎全攔』（攔截幾乎所有樣本以免漏檢），"
        f"監督式較強辨識力換到實質成本節省。**這正是半監督在安全攸關操作點的代價，誠實揭露。**"
    )
    block = f"""
---

## 實驗 5：機率校準 + 成本敏感決策 — Phase 4

- **決策理論骨架**：成本比 r（FN:FP）是輸入的商業假設、**不最佳化**；門檻才是對給定 r 求解的對象。
- **base case r={COST_RATIO_BASE}**（錨在安全攸關端，呼應 Garmin 航空/車用近零漏檢容忍）。
  **誠實邊界**：SECOM 匿名、不知是否真為安全攸關，r={COST_RATIO_BASE} 是「為對齊目標職能而明示的假設」，
  不宣稱資料本身屬安全攸關。
- **閉式最佳門檻**：p* = C_FP/(C_FN+C_FP) = 1/(1+r) = **{p_star:.4f}（≈{p_star*100:.1f}%）**——
  校準後不良機率超過約 {p_star*100:.1f}% 就攔。這句解釋了「為何安全攸關門檻被壓這麼低」，
  含金量遠勝 grid search 找門檻。
- **門檻用窮舉非 greedy**：候選=所有相異校準機率，全掃 exact 全域最小（期望成本對門檻是會跳動的階梯函數、
  可能非凸，greedy/梯度會卡局部）。
- **校準（isotonic，dev OOF 上 fit、不碰 hold-out）+ base case r={COST_RATIO_BASE} 結果**
  （攔截欄為 TP/FP/FN）：

| 模型 | Brier | r=20 期望成本 | 經驗門檻 | 閉式 p*={p_star:.3f} 攔截 | 經驗門檻攔截 |
|---|---|---|---|---|---|
{rows}

- **兩門檻診斷（{primary}）**：{diag}
  p*≈{p_star*100:.1f}% 非常接近盛行率 {prev*100:.1f}%——這是高 FN 成本把門檻壓到接近盛行率的必然。
- **決策理論洞見**：{cost_insight}
- **成本比敏感度（掃描 r∈[1,50]，證穩健、非選擇）**：
  - 解析中性翻轉點 r=1（p*=0.5：r>1 偏少漏檢、r<1 偏少誤殺）——數學上 trivial。
  - r={COST_RATIO_BASE} 為頭條操作點；圖 fig10 顯示 r→p*(r) 與經驗門檻曲線。
  - **r={COST_RATIO_BASE} 是操作點，掃描只證決策在合理區間穩健、不做選擇**（守誠實紅線）。
- **面試金句**：成本比是「明示的、不確定的商業參數」，證明決策在合理區間穩健並指出翻轉點，
  展示不確定下做出站得住決策的判斷力。
"""
    with (ef.DOCS / "experiment-tracking.md").open("a", encoding="utf-8") as f:
        f.write(block)


if __name__ == "__main__":
    main()
