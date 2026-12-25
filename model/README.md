# 模型与运行环境说明

本目录包含 TaskFlow AI 服务的训练产物、模型元数据和运行环境配置。模型用于两项任务：

1. **任务延期风险预测**：输入 19 维任务快照，输出延期概率、风险等级及 Top-5 SHAP 影响因素。
2. **任务标签推荐**：输入任务标题与描述，输出 8 类标签的 Top-3 概率。

## 1. 模型产物清单

| 文件/目录 | 大小（约） | 版本 | 说明 |
| --- | ---: | --- | --- |
| `risk_lgbm.joblib` | 0.9 MB | `taskflow-risk-lgbm-1.1.0` | LightGBM 二分类模型，19 维特征，阈值 0.53 |
| `risk_meta.json` | 1.4 KB | 同上 | 风险模型参数、阈值、5 折 CV 与留出集指标 |
| `risk_best_params.json` | 294 B | — | 16 组随机搜索得到的最优参数记录 |
| `tag_bert/` | 约 409 MB | `taskflow-tags-bert-2.0.0` | `bert-base-chinese` 微调后的 8 标签多标签模型（Hugging Face 格式） |
| `tag_bert_meta.json` | 2.4 KB | 同上 | BERT 标签模型训练参数、验证/留出集指标、训练历史 |
| `text_tags.joblib` | 0.8 MB | `taskflow-tags-tfidf-1.1.0` | TF-IDF + One-vs-Rest 逻辑回归降级模型 |
| `text_meta.json` / `text_meta_tfidf.json` | 1.7 KB | 同上 | TF-IDF 降级模型指标 |
| `text_best_params.json` | 79 B | — | TF-IDF 逻辑回归调参结果（C=0.1） |

`tag_bert/` 文件说明：

```text
tag_bert/
├─ config.json            BERT 模型结构配置
├─ tokenizer.json         中文分词器词表与规则
├─ tokenizer_config.json  分词器配置
└─ model.safetensors      微调后的模型权重（409 MB，Git LFS 托管）
```

### 关键指标（留出集 6000 条）

| 模型 | 指标 |
| --- | --- |
| LightGBM 风险模型 | ROC-AUC 0.8745，PR-AUC 0.8040，F1 0.7047，Brier 0.1405 |
| BERT 标签模型 | Micro-F1 0.8882，Macro-F1 0.8881，子集准确率 0.7638，Hamming 0.0414 |
| TF-IDF 降级模型 | Micro-F1 0.8873，Macro-F1 0.8872，子集准确率 0.7640，Hamming 0.0418 |

## 2. 运行环境

### 2.1 实测环境

- 操作系统：Windows 11（Linux / macOS 同样可运行）
- Python：3.13.7（建议 3.10 及以上）
- CPU：推理可用纯 CPU；训练 BERT 建议 NVIDIA GPU（本机为 NVIDIA GeForce RTX 4050 Laptop GPU 6 GB，CUDA 12.4）
- 内存：建议 8 GB 及以上（加载 BERT 推理约需 1.2~1.5 GB 内存）

### 2.2 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` 中列出已实测通过的依赖版本；其中 PyTorch 可在无 NVIDIA GPU 的机器上改装 CPU 版本：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

具体版本以 `requirements.txt` 为准（FastAPI 0.142.2、LightGBM 4.7.0、scikit-learn 1.10.0、PyTorch 2.6.0、Transformers 5.27.1、safetensors 0.8.0 等）。

## 3. 部署到项目中

1. 将本目录下所有文件复制到 TaskFlow 项目的 `ai-service/models/` 目录，使结构为：

```text
ai-service/models/
├─ risk_lgbm.joblib
├─ risk_meta.json
├─ text_tags.joblib
├─ text_meta.json
├─ tag_bert/
├─ tag_bert_meta.json
└─ ...
```

2. 在 `ai-service/` 目录启动服务：

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

3. 验证模型是否加载成功：

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

正常情况下 `/health` 返回 `status: ok`、`risk_model: true`、`text_model: true`；`/v1/models` 中 `text_backend` 应为 `bert`。如果 `tag_bert/` 缺失或不完整，服务会自动降级为 TF-IDF（`text_backend: tfidf`），仍可返回标签推荐结果。

## 4. 模型输入约定

- 风险模型：19 维特征顺序为 `priority_num`、`status_num`、`plan_days`、`age_days`、`days_to_deadline`、`subtask_count`、`subtask_done_ratio`、`dep_count`、`dep_unfinished_count`、`comment_count`、`comment_cnt_7d`、`desc_len`、`tag_count`、`has_attachment`、`assignee_load`、`assignee_on_time_rate`、`assignee_avg_delay_days`、`rework_count`、`project_open_tasks`。
- 标签模型：任务标题与描述拼接后编码，`max_length=96`，输出 8 个 Sigmoid 概率。
- 风险等级：概率 ≥ 0.70 为高风险，≥ 0.45 且 < 0.70 为中风险，< 0.45 为低风险；若 `days_to_deadline < 0` 直接判为高风险（概率 1.0）。

## 5. Git LFS 提示

`tag_bert/model.safetensors` 超过 GitHub 普通文件 100 MB 限制，已使用 Git LFS 管理。克隆前执行：

```bash
git lfs install
git clone https://github.com/moshenk/TaskFlow.git
cd TaskFlow
git lfs pull
```

若只需下载权重，可在 GitHub 网页打开 `model/tag_bert/model.safetensors` 后点击 **Download raw file**。