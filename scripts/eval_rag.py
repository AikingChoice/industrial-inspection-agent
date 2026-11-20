"""工业巡检 RAG 检索质量评测脚本：
在 40 条工业故障知识库上运行 20 条典型巡检异常查询（覆盖单测点、多测点组合、设备差异与方向区分），
统计 Hit@1、Hit@3、MRR 与平均检索延迟，并生成 docs/rag_eval_report.md。
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("APP_ENV", "test")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.knowledge_base import FaultKnowledgeBase

EVAL_QUERIES = [
    ("设备 CNC-Machine-01 出现异常:\n- vibration 读数 14.5，超过上限 12\n- temperature 读数 88，超过上限 85", {"F001", "F007", "F039"}),
    ("设备 CNC-Machine-01 出现异常:\n- temperature 读数 96，超过上限 85（冷却液循环异常）", {"F002", "F020", "F034"}),
    ("设备 RoboticArm-03 出现异常:\n- pressure 读数 0.45，低于下限 0.8，动作迟缓", {"F003", "F018", "F033"}),
    ("设备 CNC-Machine-01 出现异常:\n- temperature 读数 98，超过上限 85\n- vibration 读数 15.2，超过上限 12\n- rpm 读数 3650，超过上限 3500", {"F004", "F017"}),
    ("设备 CNC-Machine-02 出现异常:\n- rpm 读数 420，低于下限 500\n- vibration 读数 13.0，超过上限 12（皮带传动效率下降）", {"F006"}),
    ("设备 CNC-Machine-01 出现异常:\n- vibration 读数 16.0，超过上限 12，高转速刀柄偏心", {"F009"}),
    ("设备 HydraulicStation-01 出现异常:\n- pressure 读数 4.2，超过上限 3.5\n- temperature 读数 91，超过上限 85", {"F010"}),
    ("设备 RoboticArm-02 出现异常:\n- vibration 读数 13.8，超过上限 12，关节重复定位抖动", {"F011"}),
    ("设备 RoboticArm-01 出现异常:\n- temperature 读数 90，超过上限 85，电柜散热风扇异常", {"F012"}),
    ("设备 CNC-Machine-01 出现异常:\n- pressure 读数 0.5，低于下限 0.8，换刀夹紧力不足", {"F013"}),
    ("设备 CNC-Machine-01 出现异常:\n- temperature 读数 8，低于下限 15，冬季冷启动阻力大", {"F015"}),
    ("设备 CNC-Machine-01 出现异常:\n- vibration 读数 17.5，超过上限 12\n- rpm 读数 350，低于下限 500，切削中刀具崩刃", {"F017"}),
    ("设备 RoboticArm-04 出现异常:\n- pressure 读数 0.55，低于下限 0.8，气动夹爪抓料打滑", {"F018"}),
    ("设备 RoboticArm-02 出现异常:\n- temperature 读数 93，超过上限 85\n- vibration 读数 13.5，超过上限 12，抱闸未释放摩擦", {"F021"}),
    ("设备 HydraulicStation-02 出现异常:\n- pressure 读数 0.4，低于下限 0.8\n- vibration 读数 14.2，超过上限 12，液压泵吸空气蚀", {"F022"}),
    ("设备 AirCompressor-01 出现异常:\n- pressure 读数 4.1，超过上限 3.5，安全阀起跳", {"F023"}),
    ("设备 AirCompressor-01 出现异常:\n- temperature 读数 94，超过上限 85\n- pressure 读数 0.7，低于下限 0.8，油冷却器积灰", {"F024"}),
    ("设备 CNC-Machine-03 出现异常:\n- rpm 读数 0，低于下限 500，编码器脉冲丢失", {"F026"}),
    ("设备 Conveyor-01 出现异常:\n- rpm 读数 320，低于下限 500\n- vibration 读数 13.6，超过上限 12，托辊卡阻", {"F031"}),
    ("设备 CNC-Machine-01 出现异常:\n- 多测点读数冻结并出现 NaN 无效值，网关丢包", {"F040"}),
]


def evaluate():
    kb = FaultKnowledgeBase(mode="keyword")
    kb.load_cases()

    hit1, hit3, rr_sum = 0, 0, 0.0
    latencies_ms = []
    rows = []

    for idx, (query, expected_ids) in enumerate(EVAL_QUERIES, 1):
        t0 = time.perf_counter()
        res = kb.query(query, n_results=3)
        dt = (time.perf_counter() - t0) * 1000
        latencies_ms.append(dt)

        top_ids = [r["fault_id"] for r in res]
        rank = next((i + 1 for i, fid in enumerate(top_ids) if fid in expected_ids), None)
        if rank == 1:
            hit1 += 1
        if rank is not None and rank <= 3:
            hit3 += 1
            rr_sum += 1.0 / rank

        rows.append((idx, query.splitlines()[-1][:36], sorted(expected_ids), top_ids, rank or "Miss"))

    total = len(EVAL_QUERIES)
    metrics = {
        "kb_size": len(kb.cases),
        "queries": total,
        "hit_at_1": round(hit1 / total, 4),
        "hit_at_3": round(hit3 / total, 4),
        "mrr": round(rr_sum / total, 4),
        "avg_latency_ms": round(sum(latencies_ms) / total, 3),
    }

    lines = [
        "# RAG 检索质量评测报告",
        "",
        f"> 知识库规模：{metrics['kb_size']} 条工业故障案例（`rag/data/fault_cases.json`）",
        f"> 评测集：{metrics['queries']} 条典型工业巡检异常查询（覆盖单测点、多测点组合、设备差异与方向区分）",
        "> 检索模式：离线多信号加权检索（传感器集合特异性 + 设备类型 + 异常方向 + 中文 2-gram）",
        "",
        "## 1. 汇总指标",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| Hit@1（首位命中率） | {metrics['hit_at_1'] * 100:.1f}% |",
        f"| Hit@3（Top-3 召回率） | {metrics['hit_at_3'] * 100:.1f}% |",
        f"| MRR@3（平均倒数排名） | {metrics['mrr']:.4f} |",
        f"| 平均检索耗时 | {metrics['avg_latency_ms']:.3f} ms |",
        "",
        "## 2. 逐例明细",
        "",
        "| # | 查询摘要 | 期望案例 | Top-3 返回 | 命中位次 |",
        "|---:|---|---|---|---:|",
    ]
    for idx, summary, exp, top_ids, rank in rows:
        lines.append(f"| {idx} | {summary} | {', '.join(exp)} | {', '.join(top_ids)} | {rank} |")

    report_path = ROOT / "docs" / "rag_eval_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("RAG Eval Metrics:", metrics)
    print("Saved report to:", report_path)


if __name__ == "__main__":
    evaluate()
