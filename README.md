# TaskFlow 数据集与 AI 模型

本仓库为《人工智能基础》期末项目 **TaskFlow 任务协作平台** 的数据集与模型公开仓库，对应第九组答辩项目。仓库按课程要求分为两个文件夹：

- `dataset/`：30000 条任务延期风险与标签推荐数据集，含原始标注数据、训练/留出划分、数据字典与生成脚本。
- `model/`：训练好的模型参数、模型元数据、运行环境配置说明与推理依赖。

## 项目与成员

- 组号：第九组
- 成员：2024110302 曹焜、2024110315 韩羽、2024110319 胡逸凡、2024110307 单湘林、2024110310 邓鑫雨
- 项目：TaskFlow 任务协作平台（Vue 3 + Spring Boot 3 + FastAPI）
- 算法文档：《结合 LightGBM 与 SHAP 的任务延期风险预测及标签推荐算法》

## dataset 文件夹

详见 [`dataset/README.md`](dataset/README.md)。

| 项目 | 说明 |
| --- | --- |
| 原始数据 | `dataset/raw/tasks_raw.csv`，30000 条、28 列 |
| 训练集 | `dataset/processed/train.csv`，24000 条（8:2 分层抽样） |
| 留出集 | `dataset/processed/test.csv`，6000 条 |
| 生成脚本 | `dataset/generate_dataset.py`（固定随机种子 20261213，可复现） |
| 延期标签 | `risk_label`；延期 9496 条（31.65%），不延期 20504 条（68.35%） |
| 标签列 | `tags`，8 类业务标签的多标签文本，平均每条 1.64 个 |

数据为按业务规则生成的冷启动模拟数据，不包含手机号、邮箱等隐私字段，也未爬取外部数据。

## model 文件夹

详见 [`model/README.md`](model/README.md) 与 [`model/requirements.txt`](model/requirements.txt)。

| 模型 | 产物路径 | 版本 | 留出集指标 |
| --- | --- | --- | --- |
| 延期风险预测（LightGBM） | `model/risk_lgbm.joblib` | `taskflow-risk-lgbm-1.1.0` | ROC-AUC 0.8745，PR-AUC 0.8040，F1 0.7047 |
| 标签推荐（BERT-base-chinese 微调） | `model/tag_bert/` | `taskflow-tags-bert-2.0.0` | Micro-F1 0.8882，Macro-F1 0.8881 |
| 标签推荐降级（TF-IDF + 逻辑回归） | `model/text_tags.joblib` | `taskflow-tags-tfidf-1.1.0` | Micro-F1 0.8873，Macro-F1 0.8872 |

`model/tag_bert/model.safetensors` 是 409 MB 的 BERT 微调权重，使用 **Git LFS** 托管。克隆仓库前请先安装 Git LFS：

```bash
git lfs install
git clone https://github.com/moshenk/TaskFlow.git
cd TaskFlow
git lfs pull
```

如果不使用 Git LFS，也可以在 GitHub 网页进入 `model/tag_bert/model.safetensors`，点击 **Download raw file** 下载完整权重。

## 运行环境与快速校验

运行环境与依赖版本见 [`model/README.md`](model/README.md) 和 `model/requirements.txt`。模型推理需要 Python 3.10 及以上，核心依赖为 FastAPI、LightGBM、scikit-learn、PyTorch、Transformers、safetensors；CPU 即可完成推理，GPU 仅用于加速训练。

将本仓库的 `model/` 目录内容放到项目 `ai-service/models/` 下，再按 `ai-service/run.cmd` 启动服务，即可访问：

- 健康检查：`http://127.0.0.1:8000/health`
- 模型信息：`http://127.0.0.1:8000/v1/models`
- 接口文档：`http://127.0.0.1:8000/docs`

> 本仓库内容仅用于课程作业与教学演示。