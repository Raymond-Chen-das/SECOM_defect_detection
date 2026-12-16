# SECOM 半導體製程瑕疵偵測：半監督異常偵測的誠實評估

> SECOM defect detection with supervised and anomaly models. Compare average precision, a fixed inspection budget and a hypothetical cost ratio on a later sample.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12%20(CPU)-red)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 一句話

> 在 fail 標籤極稀缺（**6.64%**）、特徵匿名高維（**590 維**）的真實半導體製程資料上，
> **半監督異常偵測能不能逼近監督式分類的瑕疵辨識力？**
> 同時檢查排序、固定查驗量和假設成本。

開發集 1,175 筆中有 90 筆瑕疵。依折外分數取前 5%（四捨五入為 59 筆），XGBoost、IF、AE、LOF 分別找出 15、9、10、8 筆。

**後期檢查**　假設漏檢成本為誤報的 20 倍，後期 392 筆資料中，XGBoost 誤報 179 筆、漏掉 6 筆，成本 179＋6×20＝299。全部放行會漏掉 14 筆，成本 280。未證實模型能降低後期成本。

---

## 原開發集結果（五折重複五次，固定折外分數做 bootstrap）

| 範式 | 模型 | PR-AUC [95% CI] | 佔監督式 |
|---|---|---|---|
| 監督式 | XGBoost | **0.183** [0.148, 0.250] | 100%（對照） |
| 無監督 | Isolation Forest | 0.115 [0.085, 0.182] | **63%** |
| 半監督 | **Autoencoder** | 0.113 [0.092, 0.155] | 62% |
| 古典 AD | LOF | 0.102 [0.084, 0.138] | 55% |

各模型使用不同程度的標籤資訊。IF、LOF 擬合全部訓練列，AE 依標籤篩出合格品。本案的 PR-AUC 使用 average precision（AP）。舊表 63% 與 62% 是 IF、AE 的 AP 各自除以 XGBoost AP，不能當成瑕疵召回率。

2026-12-16 由原始 CSV 重訓四個主模型。舊表保留封存結果，XGBoost、IF、LOF 折外分數逐筆一致。AE 使用兩個 PyTorch CPU 執行緒，重訓 AP 0.113015，封存 AP 0.113085，個別重建誤差最大絕對差約 9.63，原因未隔離。前 59 筆中的瑕疵數均為 10，不能宣稱逐筆完全重現。

固定每筆重跑後的折外分數，以同一列為單位成對重抽 3,000 次（seed 42）。AE 減 IF 的 AP 差約 −0.0022，百分位法 95% 區間為 [−0.0484, 0.0294]。區間容許兩個方向的差異，未納入重訓變異或時間相依性。

### 方法選擇
中位數插補比 MICE 省時。SMOTE 的 AP 點估計低於權重法。兩項均未做等效性檢驗。

---

## 關鍵圖表

**開發集 PR 曲線**　以瑕疵率 0.0766 為參考。

![PR 疊圖](reports/figures/fig07_pr_overlay.png)

**Autoencoder 怎麼運作**：只學「正常」樣本，用重建誤差當異常分數。pass/fail 分布大幅重疊、fail 僅略高 → 誠實解釋為何 PR-AUC 僅 ~0.11。

![AE 重建誤差](reports/figures/fig08_ae_recon_error.png)

**開發集成本**　假設成本比 20，已校準機率的理論門檻為 1/21。開發集同時用於擬合校準器與比較門檻，不能推論部署成本。

![成本敏感度](reports/figures/fig10_cost_sensitivity.png)

**原時間外推結果**　末段瑕疵率從 7.66% 降到 3.57%。此圖比較排序能力，重驗成本見[完整報告](reports/final-report.md)。

![時間外推](reports/figures/fig11_time_holdout.png)

---

## 評估方法

- **統一評估框架**：三範式輸出（分類機率 / IF 異常分數 / AE 重建誤差）統一轉成「風險排序分數」，
  用同一組指標（PR-AUC、top-k% lift、低 FPR partial AUC）公平比較；**全程禁用 accuracy 當主秀**
  （全猜 pass 即 92% accuracy 但 fail recall=0）。
- 原版先用全開發集排除高缺失與常數欄。重驗時改在各訓練折篩選，25 折都保留相同 444 欄。AE 在外折訓練的合格品內補值及標準化，再切出早停集，故內部早停集參與了前處理，外折測試未參與。
- 較晚的 392 筆只做時間外推。這次重驗沿用原資料，沒有新的獨立測試集。
- **機率校準 + 決策理論**：isotonic 校準（reliability + Brier）；成本比當「明示的商業假設、不最佳化」，
  門檻用窮舉求全域最小（非 greedy）；閉式 `p*=1/(1+r)` 解釋「為何安全攸關門檻被壓這麼低」。
- 區間只衡量既有折外分數的抽樣變異。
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
│   ├── 03_supervised_xgb.py      # 監督式 XGBoost 對照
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

本次重驗可單獨執行 `python src/verify_oof.py`。只需原始 CSV 和套件，若本機有舊 OOF 檔會另做比對。上方 00–07 會寫入報表，建議在獨立副本執行。

- 全域隨機種子 `SEED=42`（numpy / scikit-learn / xgboost / torch）。
- 中間資料一律落地為 `.parquet`/`.csv`（不入版控，可重建）。

---

## 技術棧

`Python 3.13` ｜ `pandas` ｜ `scikit-learn`（IsolationForest / LOF / IterativeImputer / 校準 / 指標）
｜ `XGBoost` ｜ `PyTorch`（CPU，Autoencoder）｜ `imbalanced-learn`（SMOTE）｜ `plotly` + `kaleido`（視覺化）

---

## 適用範圍

成本比是假設，實際查驗能力與成本未知。時間外推只有 14 筆瑕疵，各模型的 AP 與盛行率之比變動方向不同，無法排除偶然波動。

---

*課程專題（誠實標示），方法論做到專題深度。資料來源：[UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom)。*
