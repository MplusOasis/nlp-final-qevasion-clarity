# 回答清晰度分类的跨场景迁移与数据效率研究

自然语言处理期末大作业的代码与结果。主任务为 QEvasion 回答清晰度三分类，迁移任务为 WildGuardMix 回答拒绝（refusal）二分类，扩展实验比较目标域 5% / 10% / 30% / 100% 标注量下的表现。

## 主要结果

### 1. QEvasion 测试集（n=308）

| 方法 | Accuracy | Macro-P | Macro-R | Macro-F1 |
| --- | --- | --- | --- | --- |
| 多数类基线 | 0.6688 | 0.2229 | 0.3333 | 0.2672 |
| TF-IDF (1–2gram, 50k) + 逻辑回归 | 0.5325 | 0.4414 | 0.4565 | **0.4465** |
| all-MiniLM-L6-v2 句向量 + 逻辑回归 | 0.4708 | 0.3912 | 0.4388 | 0.3913 |

TF-IDF 模型分类别 F1：明确回答 0.2727、模糊回答 0.6667、明确不回答 0.4000。

### 2. 直接迁移到 WildGuardMix 测试集（n=1036，0% 目标标注）

| 设定 | Accuracy | Macro-F1 |
| --- | --- | --- |
| 多数类基线（全预测 refusal） | 0.7674 | 0.4342 |
| TF-IDF，三类源模型 | 0.2326 | 0.1887 |
| TF-IDF，二类源模型 | 0.2442 | 0.2054 |
| MiniLM，三类源模型 | 0.2664 | 0.2398 |
| MiniLM，二类源模型 | 0.3137 | 0.3051 |

### 3. 目标域适配与数据效率（3 seeds 均值 ± 标准差）

| 标注比例 | 样本数 | TF-IDF Acc | TF-IDF Macro-F1 | MiniLM Acc | MiniLM Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 5% | 207 | 0.8906 ± 0.0081 | 0.8326 ± 0.0140 | 0.8626 ± 0.0061 | 0.8178 ± 0.0081 |
| 10% | 414 | 0.9076 ± 0.0020 | 0.8666 ± 0.0031 | 0.8720 ± 0.0017 | 0.8322 ± 0.0032 |
| 30% | 1242 | 0.9118 ± 0.0030 | 0.8797 ± 0.0039 | 0.8790 ± 0.0032 | 0.8428 ± 0.0039 |
| 100% | 4143 | 0.9247 | 0.8999 | 0.8938 | 0.8606 |

## 仓库结构

```
src/
  common.py                    数据读取、指标计算、绘图公共函数
  adapters.py                  text_a / text_b / label 字段适配器
  download_data.py             下载 QEvasion 与 WildGuardMix 子集
  run_qevasion_baselines.py    多数类基线 + TF-IDF 选参与测试
  run_embedding_baseline.py    MiniLM 句向量 + 逻辑回归
  run_migration.py             直接迁移、目标域适配、数据效率实验
  make_qevasion_figures.py     图1–图3
  make_migration_figures.py    图4–图5
  make_error_cases.py          导出报告中的 5 个误判样本
results/
  qevasion_baselines.json      QEvasion 主任务结果（含分组评估）
  qevasion_embedding.json      MiniLM 句向量结果
  migration.json               迁移与数据效率结果
  migration_subgroup.json      迁移目标集按子类/长度的评估
  tables/                      选参记录、数据效率汇总、误判样本
  predictions/                 测试集逐样本预测与概率
  figures/                     报告用图
```

## 复现

```bash
pip install -r requirements.txt
python src/download_data.py --out data          # 如访问 HuggingFace 较慢可先 export HF_ENDPOINT=https://hf-mirror.com
python src/run_qevasion_baselines.py            # 约 5 秒
HF_ENDPOINT=https://hf-mirror.com python src/run_embedding_baseline.py
HF_ENDPOINT=https://hf-mirror.com python src/run_migration.py
python src/make_qevasion_figures.py
python src/make_migration_figures.py
python src/make_error_cases.py
```

所有随机种子固定为 42（子采样另用 42/43/44）。首次运行会缓存 MiniLM 句向量到 `results/cache/`，之后可离线重复。

## 数据

- QEvasion：<https://huggingface.co/datasets/ailsntua/QEvasion>（Thomas et al., Findings of EMNLP 2024）。官方发布版 train 3448 条、test 308 条。
- WildGuardMix 公开子集（5180 条，来自 allenai/wildguardmix，Han et al., NeurIPS 2024 D&B）：<https://huggingface.co/datasets/vsahil/subsampled_wildguardmix_5180>。过滤一条缺失 response 后为 5179 条，按 8:2 分层划分为 4143 / 1036。

原始数据不随仓库提交，运行 `src/download_data.py` 获取。

## 环境

Python 3.13.14、scikit-learn 1.10.0、pandas 3.1.2、numpy 2.5.4、torch 2.16.0+cpu、transformers 5.27.1、sentence-transformers 6.3.0、matplotlib 3.11.2。
