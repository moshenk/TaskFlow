# -*- coding: utf-8 -*-
"""生成任务延期风险数据集的冷启动模拟数据。

真实项目上线后可用 `scripts/load_real_csv.py` 换成本平台导出的历史任务，
本脚本只负责在没有任何历史数据时打通「数据 -> 训练 -> 评估 -> 部署」链路。

模拟逻辑（与业务解释一致）：
    实际耗时 = 计划工期 × 工作复杂度 / 成员能力 + 噪声
    延期标签 = 实际耗时 > 计划工期
快照特征（剩余天数、已进行天数、子任务完成率等）在任务执行过程中随机取点，
避免特征里出现「已延期」这类标签泄漏。
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

SEED = 20261213

TAG_POOL = ["前端", "后端", "测试", "文档", "设计", "运维", "数据", "算法"]

# 每个标签的标题模板，混合通用词，避免文本模型学到过于干净的边界
TITLE_TEMPLATES = {
    "前端": ["{obj}页面联调与样式优化", "{obj}组件重构", "实现{obj}交互弹窗", "{obj}列表分页与筛选"],
    "后端": ["{obj}接口开发与联调", "{obj}服务性能优化", "重构{obj}业务逻辑", "{obj}权限校验补全"],
    "测试": ["{obj}模块回归测试", "补充{obj}单元测试", "{obj}接口自动化用例", "{obj}缺陷复现与验证"],
    "文档": ["编写{obj}使用说明", "整理{obj}接口文档", "更新{obj}部署手册", "补{obj}需求文档"],
    "设计": ["{obj}界面视觉稿设计", "{obj}交互流程梳理", "输出{obj}高保真原型", "{obj}图标与配色规范"],
    "运维": ["{obj}环境部署脚本", "{obj}日志采集配置", "搭建{obj}监控告警", "{obj}容器化改造"],
    "数据": ["{obj}数据清洗脚本", "{obj}报表口径核对", "构建{obj}统计看板", "{obj}数据迁移校验"],
    "算法": ["{obj}推荐策略调优", "{obj}风险模型特征工程", "{obj}文本分类实验", "{obj}排序算法对比"],
}

OBJECTS = [
    "任务列表", "项目详情", "登录注册", "消息中心", "数据看板", "成员管理",
    "附件上传", "评论模块", "通知推送", "权限菜单", "统计报表", "搜索模块",
    "移动端适配", "导出功能", "审批流转", "操作日志",
]

DESC_SNIPPETS = [
    "需要与产品确认交互细节，完成后提交自测报告。",
    "涉及历史数据兼容，注意回归验证。",
    "依赖上游接口，联调前先对齐字段。",
    "本周内必须给出可演示版本。",
    "按现有代码规范实现，补充必要注释。",
    "需评估对性能的影响，压测后再上线。",
]

# 每个标签在描述里的业务线索（同义改写，避免关键词与标签一一对应造成泄漏）
TAG_HINTS = {
    "前端": ["页面样式与组件拆分需要调整", "交互细节和布局要跟着改", "视图层渲染逻辑需要梳理"],
    "后端": ["接口与业务逻辑要一起改", "服务端数据处理需要重构", "数据库读写链路需要核对"],
    "测试": ["要补自动化用例并做回归", "需要覆盖边界场景再验收", "缺陷复现后再验证一轮"],
    "文档": ["整理使用说明和接口手册", "把流程沉淀成文档", "更新交付材料与说明"],
    "设计": ["先出视觉稿再落地", "交互原型需要评审", "配色与图标规范要统一"],
    "运维": ["部署脚本和环境要同步", "日志与监控需要补齐", "容器化配置需要调整"],
    "数据": ["数据口径和统计规则要对齐", "报表数据需要清洗核对", "指标计算逻辑要复核"],
    "算法": ["特征与模型参数需要调优", "训练实验要再做一轮对比", "推理效果需要评估"],
}


@dataclass
class AssigneeProfile:
    assignee_id: int
    on_time_rate: float      # 历史准时率
    avg_delay_days: float    # 历史平均延期天数
    load: int                # 当前在手任务数


def build_assignees(rng: np.random.Generator, n: int = 40) -> list[AssigneeProfile]:
    profiles = []
    for i in range(1, n + 1):
        on_time = float(np.clip(rng.beta(5, 3), 0.05, 0.98))
        avg_delay = float(max(0.0, (1 - on_time) * rng.gamma(2.0, 2.2)))
        load = int(rng.integers(0, 9))
        profiles.append(AssigneeProfile(i, round(on_time, 4), round(avg_delay, 2), load))
    return profiles


def generate(n_rows: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    assignees = build_assignees(rng)
    rows = []

    for i in range(1, n_rows + 1):
        prof = assignees[int(rng.integers(0, len(assignees)))]

        priority = str(rng.choice(["LOW", "MEDIUM", "HIGH"], p=[0.25, 0.5, 0.25]))
        priority_num = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[priority]
        status = str(rng.choice(["TODO", "DOING", "REVIEW"], p=[0.3, 0.55, 0.15]))
        status_num = {"TODO": 0, "DOING": 1, "REVIEW": 2}[status]

        plan_days = float(np.clip(rng.gamma(2.2, 3.2) + 1, 1, 45))
        subtask_count = int(rng.integers(0, 9)) if rng.random() < 0.55 else 0
        dep_count = int(rng.integers(0, 5)) if rng.random() < 0.35 else 0
        dep_unfinished = int(rng.integers(0, dep_count + 1)) if dep_count else 0

        # 文本标签：1~3 个
        n_tags = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        tags = list(rng.choice(TAG_POOL, size=n_tags, replace=False))
        if rng.random() < 0.10:  # 标签噪声：模拟人工标注不一致
            tags[int(rng.integers(0, len(tags)))] = str(rng.choice(TAG_POOL))
            tags = list(dict.fromkeys(tags))
        obj = str(rng.choice(OBJECTS))
        title = str(rng.choice(TITLE_TEMPLATES[tags[0]])).format(obj=obj)
        if rng.random() < 0.22:
            title = f"{obj}{rng.choice(['优化', '重构', '补齐', '联调'])}"
        hints = ""
        if rng.random() < 0.62:  # 近四成任务描述写得含糊，贴近真实填写习惯
            hints = "；".join(str(rng.choice(TAG_HINTS[t])) for t in tags) + "。"
        desc = f"{title}。{hints}{rng.choice(DESC_SNIPPETS)}"

        # 工作复杂度：优先级、子任务、依赖、文本长度共同抬升
        complexity = (
            1.0
            + 0.12 * priority_num
            + 0.06 * subtask_count
            + 0.09 * dep_count
            + 0.03 * len(desc) / 10.0
            + rng.normal(0, 0.28)
        )
        complexity = float(np.clip(complexity, 0.55, 2.6))

        # 成员能力：准时率越高、平均延期越少，实际耗时越短
        skill = 1.0 + 0.9 * (1 - prof.on_time_rate) + 0.05 * prof.avg_delay_days + 0.03 * prof.load
        actual_days = plan_days * complexity * skill / 2.40
        actual_days = float(max(0.5, actual_days + rng.normal(0, 1.4)))

        delay_days = actual_days - plan_days
        label = int(delay_days > 0.5)

        # 快照：执行过程中的随机时点（不超过实际耗时，也不超过计划工期太多）
        snap_ratio = float(np.clip(rng.uniform(0.15, 0.95), 0.05, 1.0))
        age_days = float(np.clip(plan_days * snap_ratio, 0.2, 60))
        days_to_deadline = plan_days - age_days
        progress = float(np.clip(age_days / actual_days, 0, 1)) if actual_days > 0 else 0.0
        subtask_done = int(round(subtask_count * progress))
        subtask_done_ratio = float(subtask_done / subtask_count) if subtask_count else 1.0

        comment_count = int(max(0, rng.poisson(1.2 + 2.2 * complexity * (1 - prof.on_time_rate))))
        comment_cnt_7d = int(max(0, rng.poisson(max(0.2, comment_count / 6))))
        rework_count = int(max(0, rng.poisson(0.3 + 1.4 * (1 - prof.on_time_rate))))

        rows.append(
            {
                "task_id": i,
                "title": title,
                "description": desc,
                "tags": ",".join(tags),
                "priority": priority,
                "priority_num": priority_num,
                "status": status,
                "status_num": status_num,
                "plan_days": round(plan_days, 2),
                "age_days": round(age_days, 2),
                "days_to_deadline": round(days_to_deadline, 2),
                "subtask_count": subtask_count,
                "subtask_done_ratio": round(subtask_done_ratio, 4),
                "dep_count": dep_count,
                "dep_unfinished_count": dep_unfinished,
                "comment_count": comment_count,
                "comment_cnt_7d": comment_cnt_7d,
                "desc_len": len(desc),
                "tag_count": len(tags),
                "has_attachment": int(rng.random() < 0.3),
                "assignee_id": prof.assignee_id,
                "assignee_load": prof.load,
                "assignee_on_time_rate": prof.on_time_rate,
                "assignee_avg_delay_days": prof.avg_delay_days,
                "rework_count": rework_count,
                "project_open_tasks": int(rng.integers(3, 40)),
                "delay_days": round(delay_days, 2),
                "risk_label": label,
            }
        )

    return pd.DataFrame(rows)


def profile(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "positive_rate": round(float(df["risk_label"].mean()), 4),
        "delay_days": {
            "mean": round(float(df["delay_days"].mean()), 3),
            "p50": round(float(df["delay_days"].quantile(0.5)), 3),
            "p90": round(float(df["delay_days"].quantile(0.9)), 3),
            "max": round(float(df["delay_days"].max()), 3),
        },
        "priority_dist": {k: int(v) for k, v in df["priority"].value_counts().items()},
        "status_dist": {k: int(v) for k, v in df["status"].value_counts().items()},
        "tag_count_mean": round(float(df["tag_count"].mean()), 3),
        "labels": sorted({t for tags in df["tags"] for t in tags.split(",")}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=30000)
    parser.add_argument("--out-dir", default=os.path.join("data", "raw"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = generate(args.rows)
    csv_path = os.path.join(args.out_dir, "tasks_raw.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    from sklearn.model_selection import train_test_split

    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["risk_label"])
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    train.to_csv(os.path.join("data", "processed", "train.csv"), index=False, encoding="utf-8-sig")
    test.to_csv(os.path.join("data", "processed", "test.csv"), index=False, encoding="utf-8-sig")

    os.makedirs(os.path.join("reports"), exist_ok=True)
    with open(os.path.join("reports", "dataset_profile.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_rows": len(df),
                "train_rows": len(train),
                "test_rows": len(test),
                **profile(df),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"已生成 {len(df)} 条样本 -> {csv_path}")
    print(f"训练集 {len(train)} / 测试集 {len(test)}，延期占比 {df['risk_label'].mean():.3f}")


if __name__ == "__main__":
    main()
