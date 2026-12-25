# 数据集说明

## 1. 文件清单

| 文件 | 行数 | 说明 |
| --- | ---: | --- |
| `raw/tasks_raw.csv` | 30000 | 原始标注数据，包含 19 维风险特征、任务文本、多标签与标签列 |
| `processed/train.csv` | 24000 | 训练集，按 `risk_label` 做 8:2 分层抽样，随机种子 42 |
| `processed/test.csv` | 6000 | 留出集，只在最终评估与绘图时使用一次 |
| `generate_dataset.py` | — | 冷启动数据生成脚本，默认生成 30000 条 |

生成脚本命令：

```bash
python generate_dataset.py --rows 30000 --out-dir data/raw
```

脚本固定随机种子 `20261213`；数据由业务规则生成，属于冷启动模拟数据，不含真实用户隐私，也不来自外部爬取。真实平台上线后可将本平台导出的历史任务 CSV 作为输入重新训练。

## 2. 标签定义

### 2.1 延期风险标签 `risk_label`

- `delay_days = 实际耗时 - 计划工期`（单位：天）。
- 当 `delay_days > 0.5` 时 `risk_label = 1`，否则为 `0`。
- 30000 条数据中：不延期 20504 条（68.35%），延期 9496 条（31.65%）。
- 训练集与留出集均保持相同正负比例（31.65% / 68.35%）。

### 2.2 多标签 `tags`

- 共 8 个业务标签：前端、后端、测试、文档、设计、运维、数据、算法。
- 多条标签以英文逗号分隔，例如 `文档,算法`。
- 平均每条任务 1.64 个标签；各标签出现次数在 6113~6220 之间，分布基本均衡。

## 3. 字段字典

| 字段 | 类型 | 含义 | 是否输入模型 |
| --- | --- | --- | --- |
| `task_id` | int | 任务编号 | 否（仅标识） |
| `title` | string | 任务标题 | BERT/TF-IDF 文本输入 |
| `description` | string | 任务描述 | BERT/TF-IDF 文本输入 |
| `tags` | string | 多标签真值，逗号分隔 | 评价标签；`tag_count` 作为风险特征 |
| `priority` | string | 优先级（LOW / MEDIUM / HIGH） | 否（编码为 `priority_num`） |
| `priority_num` | int | 优先级编码 0/1/2 | 是（第 1 维） |
| `status` | string | 状态（TODO / DOING / REVIEW / DONE） | 否（编码为 `status_num`） |
| `status_num` | int | 状态编码 0/1/2/3 | 是（第 2 维） |
| `plan_days` | float | 计划工期（天） | 是（第 3 维） |
| `age_days` | float | 任务已进行天数 | 是（第 4 维） |
| `days_to_deadline` | float | 距截止日期天数，可为负值表示已逾期 | 是（第 5 维） |
| `subtask_count` | int | 子任务数量 | 是（第 6 维） |
| `subtask_done_ratio` | float | 子任务完成率 0~1 | 是（第 7 维） |
| `dep_count` | int | 前置依赖数量 | 是（第 8 维） |
| `dep_unfinished_count` | int | 未完成的前置依赖数量 | 是（第 9 维） |
| `comment_count` | int | 评论总数 | 是（第 10 维） |
| `comment_cnt_7d` | int | 近 7 日评论数 | 是（第 11 维） |
| `desc_len` | int | 描述字符长度 | 是（第 12 维） |
| `tag_count` | int | 标签数量 | 是（第 13 维） |
| `has_attachment` | int | 是否包含附件（0/1） | 是（第 14 维） |
| `assignee_id` | int | 负责人编号 | 否（仅标识） |
| `assignee_load` | int | 负责人当前在手任务数 | 是（第 15 维） |
| `assignee_on_time_rate` | float | 负责人历史准时率 | 是（第 16 维） |
| `assignee_avg_delay_days` | float | 负责人历史平均延期天数 | 是（第 17 维） |
| `rework_count` | int | 返工次数 | 是（第 18 维） |
| `project_open_tasks` | int | 项目未完成任务数 | 是（第 19 维） |
| `delay_days` | float | 实际耗时减计划工期（天） | 否（标签来源，防泄漏） |
| `risk_label` | int | 是否延期（1 延期 / 0 正常） | 标签列，不作为输入特征 |

## 4. 数据划分与使用约定

- 使用 `train_test_split(..., test_size=0.2, stratify=risk_label, random_state=42)` 划分。
- 超参数调优与交叉验证只使用训练集 `processed/train.csv`（24000 条，5 折分层交叉验证）。
- BERT 训练时再从训练集中按约 9:1 划分出验证集（21600 / 2400），验证集只用于早停与模型选择。
- 留出集 `processed/test.csv`（6000 条）只用于最终评估与论文图表，不参与任何调参或早停。
- `days_to_deadline < 0` 时，线上风险规则直接判为高风险，概率置为 1.0。