# SECOM 半導體製程瑕疵偵測：半監督異常偵測的誠實評估

> **Semiconductor defect detection on the SECOM dataset — an honest, leakage-safe benchmark of semi-supervised anomaly detection vs. supervised classification, with probability calibration and cost-sensitive decision-making.**

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12%20(CPU)-red)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 一句話

> 在 fail 標籤極稀缺（**6.64%**）、特徵匿名高維（**590 維**）的真實半導體製程資料上，
> **半監督異常偵測能不能逼近監督式分類的瑕疵辨識力？**
> 用一個統一評估框架把三範式拉到同一把尺比較，並用成本敏感閾值接到真實決策。

**頭條發現**：半監督 / 無監督異常偵測在**完全不使用 fail 標籤訓練**下，達到監督式 XGBoost
PR-AUC 的 **~62–63%**——標籤稀缺場景的可行替代方案（但有天花板，誠實揭露於報告）。

---

## 核心成果（dev 上 `RepeatedStratifiedKFold(5×5)` + bootstrap 95% CI）

| 範式 | 模型 | PR-AUC [95% CI] | 佔監督式 |
|---|---|---|---|
| 監督式 | XGBoost | **0.183** [0.148, 0.250] | 100%（上限對照） |
| 無監督 | Isolation Forest | 0.115 [0.085, 0.182] | **63%** |
| 半監督 | **Autoencoder** | 0.113 [0.092, 0.155] | 62% |
| 古典 AD | LOF | 0.102 [0.084, 0.138] | 55% |

> 隨機基準 PR-AUC = 盛行率 0.077；三個 AD 的 CI 下界皆高於隨機 → **抓到真訊號而非雜訊**。

三個誠實的**負面結果**（不挑好看的講）：
- 高級插補 **MICE 未贏中位數**，卻貴 **143 倍** → 採中位數。
- **SMOTE 未贏** scale_pos_weight 權重法 → 採權重法。
- 深度學習 **Autoencoder 未實質贏過 tree-based 的 Isolation Forest** → 「DL 在小型高維表格未必贏」的方法論發現。

---

## 關鍵圖表

**三範式同尺對照（PR 曲線疊圖）**：監督式（藍）在上，三個 AD 聚於其下、皆高於隨機基準。

![PR 疊圖](reports/figures/fig07_pr_overlay.png)

**Autoencoder 怎麼運作**：只學「正常」樣本，用重建誤差當異常分數。pass/fail 分布大幅重疊、fail 僅略高 → 誠實解釋為何 PR-AUC 僅 ~0.11。

![AE 重建誤差](reports/figures/fig08_ae_recon_error.png)

**成本敏感決策**：成本比 `r=20` → 閉式最佳門檻 `p* = 1/(1+r) ≈ 0.048`；閉式（理論）與窮舉（經驗）門檻緊密貼合，證明決策穩健。

![成本敏感度](reports/figures/fig10_cost_sensitivity.png)

**時間外推壓力測試**：用最晚 25% 資料（全程封存、只碰一次）驗證。三模型 lift 仍 >1，無時間洩漏崩潰。

![時間外推](reports/figures/fig11_time_holdout.png)

---

## 方法論亮點（這份作品想證明的事）

- **統一評估框架**：三範式輸出（分類機率 / IF 異常分數 / AE 重建誤差）統一轉成「風險排序分數」，
  用同一組指標（PR-AUC、top-k% lift、低 FPR partial AUC）公平比較；**全程禁用 accuracy 當主秀**
  （全猜 pass 即 92% accuracy 但 fail recall=0）。
- **防洩漏鐵則**：所有前處理（補值/標準化/特徵選擇）只在訓練 fold `fit`；**Autoencoder 只用 pass 樣本訓練、
  fail 只當驗證、early stopping 看 pass-only 重建損失**；最晚 25% 時間外推 hold-out 全程封存、最後只碰一次。
  跑完模型後做一次獨立 fresh-eyes code-audit（0 個 Critical）。
- **雙軌驗證**：軌一重複分層 K-fold（求統計檢定力）+ 軌二時間外推（驗真實性、戳製程漂移）。
- **機率校準 + 決策理論**：isotonic 校準（reliability + Brier）；成本比當「明示的商業假設、不最佳化」，
  門檻用窮舉求全域最小（非 greedy）；閉式 `p*=1/(1+r)` 解釋「為何安全攸關門檻被壓這麼低」。
- **效果量導向 + 不確定性誠實**：每個指標報 bootstrap 信賴區間，不假裝有把握；小樣本限制如實標示。
- **可追溯**：決策與排除選項記於 [`logs/decisions.log`](logs/decisions.log)，實驗記於 [`docs/experiment-tracking.md`](docs/experiment-tracking.md)。

---

## 專案結構

```
SECOM_defect_detection/
├── src/                          # 可一鍵重建的管線（00 → 07）
│   ├── eval_framework.py         # 統一指標 + 防洩漏 CV + bootstrap CI（共用核心）
│   ├── 00_data_contract.py       # 資料契約驗證（含標籤方向獨立佐證）
│   ├── 01_eda.py                 # EDA + 結構性特徵篩選 + 時間切分
│   ├── 02_imputation_compare.py  # 中位數 vs MICE 對照
│   ├── 03_supervised_xgb.py      # 監督式 XGBoost 基準（上限對照）
│   ├── 04_smote_compare.py       # SMOTE vs 權重法對照
│   ├── 05_anomaly_detection.py   # 主軸：IF / LOF / Autoencoder
│   ├── 06_calibration_cost.py    # 機率校準 + 成本敏感門檻
│   └── 07_stress_test.py         # 壓力測試（時間外推 + 特徵消融）
├── docs/                         # 資料契約 / EDA / 評估框架 / 實驗紀錄 / 評估報告
├── reports/
│   ├── final-report.md           # 完整六段式報告（含適用邊界與限制）
│   └── figures/                  # 12 張圖
├── logs/                         # decisions.log（為什麼）+ pipeline.log（做了什麼）
├── data/uci-secom.csv            # 原始資料（UCI SECOM）
└── requirements.txt              # 鎖定版本
```

📄 **完整報告**：[`reports/final-report.md`](reports/final-report.md)（六段式：摘要 / 資料 / 方法 / 結果 / 結論限制 / 可重現）

---

## 如何重現

```bash
# 1) 建立虛擬環境並安裝鎖定版本
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux

# 2) 一鍵重建（由 raw CSV 依序跑到壓力測試與報告）
python src/00_data_contract.py
python src/01_eda.py
python src/02_imputation_compare.py
python src/03_supervised_xgb.py
python src/04_smote_compare.py
python src/05_anomaly_detection.py
python src/06_calibration_cost.py
python src/07_stress_test.py
```

- 全域隨機種子 `SEED=42`（numpy / scikit-learn / xgboost / torch）。
- 中間資料一律落地為 `.parquet`/`.csv`（不入版控，可重建）。

---

## 技術棧

`Python 3.13` ｜ `pandas` ｜ `scikit-learn`（IsolationForest / LOF / IterativeImputer / 校準 / 指標）
｜ `XGBoost` ｜ `PyTorch`（CPU，Autoencoder）｜ `imbalanced-learn`（SMOTE）｜ `plotly` + `kaleido`（視覺化）

---

## 誠實邊界（不可省略）

- 結論建立在 **SECOM 這一份**匿名、離線、單時段的資料上；絕對辨識力屬中等量級（PR-AUC ~0.11–0.18），
  「達監督式 62–63%」是「相對可行性」而非「高效能」。
- 成本比 `r=20` 是**為對齊安全攸關目標職能而明示的商業假設**，非從資料推得；不宣稱 SECOM 產品屬安全攸關。
- 時間外推結論為**定性**（hold-out 僅 14 個 fail，CI 寬）。
- 天花板源自三項先天限制：匿名特徵、小 fail 樣本、離線批次——詳見報告限制章節。

---

*課程專題（誠實標示），方法論做到專題深度。資料來源：[UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom)。*
