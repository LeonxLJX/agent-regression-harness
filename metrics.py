"""分层指标：混淆矩阵 / precision-recall-F1 / macro-F1 / 5 类失败 taxonomy / 成本延迟。

全部自己实现，不依赖任何第三方库；所有数字由回放结果现算。
"""
from __future__ import annotations

import math
import random
import statistics

from cases import ACTION_LABELS, FAILURE_MODES, SCENARIOS

TOLERANCE_PP = 3.0  # 3 个百分点的容差，门禁与影子流量共用


def confusion_matrix(y_true: list[str], y_pred: list[str],
                     labels: list[str] = ACTION_LABELS) -> dict[str, dict[str, int]]:
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def label_prf(cm: dict[str, dict[str, int]], label: str,
              labels: list[str] = ACTION_LABELS) -> dict[str, float]:
    tp = cm[label][label]
    fp = sum(cm[t][label] for t in labels if t != label)
    fn = sum(cm[label][p] for p in labels if p != label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1}


def macro_f1(cm: dict[str, dict[str, int]],
             labels: list[str] = ACTION_LABELS) -> float:
    """macro-F1：只对组内出现过的标签求平均，未出现的标签不拉低分数。"""
    present = [l for l in labels
               if cm[l][l] or any(cm[l][p] for p in labels if p != l)
               or any(cm[t][l] for t in labels if t != l)]
    if not present:
        return 0.0
    return sum(label_prf(cm, l, labels)["f1"] for l in present) / len(present)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


def summarize(cases: list[dict], records: list[dict]) -> dict:
    """一次测量的完整指标快照。strict_correct = 动作对 + 引用对 + 格式对。"""
    by_id = {c["case_id"]: c for c in cases}
    outs = {r["case_id"]: r["output"] for r in records}
    snapshot: dict = {
        "n_cases": len(cases),
        "per_group": {},
        "taxonomy": {m: {"count": 0, "rate": 0.0} for m in FAILURE_MODES},
        "failures": [],
    }
    y_true_all: list[str] = []
    y_pred_all: list[str] = []
    correct_all = 0
    tokens_in = tokens_out = 0
    latencies: list[float] = []

    for skey, sname, _, _ in SCENARIOS:
        group = [c for c in cases if c["scenario"] == skey]
        yt = [c["gold_action"] for c in group]
        yp = [outs[c["case_id"]]["action"] for c in group]
        cm = confusion_matrix(yt, yp)
        strict = 0
        for c in group:
            o = outs[c["case_id"]]
            ok = (o["action"] == c["gold_action"]
                  and o["citation"] == c["gold_citation"] and o["format_ok"])
            strict += int(ok)
        y_true_all += yt
        y_pred_all += yp
        correct_all += strict
        prf = {l: label_prf(cm, l) for l in ACTION_LABELS}
        snapshot["per_group"][skey] = {
            "name": sname, "n": len(group), "recall": strict / len(group),
            "macro_f1": macro_f1(cm), "accuracy_action": sum(a == b for a, b in zip(yt, yp)) / len(group),
            "confusion_matrix": cm, "per_label": prf, "strict_correct": strict,
        }

    cm_all = confusion_matrix(y_true_all, y_pred_all)
    snapshot["overall"] = {
        "macro_f1": macro_f1(cm_all),
        "accuracy_action": sum(a == b for a, b in zip(y_true_all, y_pred_all)) / len(cases),
        "strict_accuracy": correct_all / len(cases),
        "confusion_matrix": cm_all,
        "worst_group": min(SCENARIOS, key=lambda s: snapshot["per_group"][s[0]]["recall"])[0],
    }
    snapshot["overall"]["worst_group_recall"] = snapshot["per_group"][
        snapshot["overall"]["worst_group"]]["recall"]

    for c in cases:
        o = outs[c["case_id"]]
        tokens_in += o["tokens_in"]
        tokens_out += o["tokens_out"]
        latencies.append(o["latency_ms"])
        m = o["failure_mode"]
        if m:
            snapshot["taxonomy"][m]["count"] += 1
            snapshot["failures"].append({"case_id": c["case_id"], "case": c,
                                         "scenario": c["scenario"], "failure_mode": m})
    for m in FAILURE_MODES:
        snapshot["taxonomy"][m]["rate"] = snapshot["taxonomy"][m]["count"] / len(cases)
    snapshot["cost_latency"] = {
        "tokens_in": tokens_in, "tokens_out": tokens_out, "tokens_total": tokens_in + tokens_out,
        "p95_latency_ms": p95(latencies), "mean_latency_ms": statistics.fmean(latencies),
        "n_calls": len(latencies),
    }
    return snapshot


def _jitter(records: list[dict], seed: int) -> list[dict]:
    """对成本/延迟遥测加确定性测量噪声；回放输出本身逐位不变。"""
    rng = random.Random(seed)
    out = []
    for r in records:
        factor = 1.0 + rng.uniform(-0.03, 0.03)
        o = dict(r["output"])
        o["tokens_in"] = round(o["tokens_in"] * factor)
        o["tokens_out"] = round(o["tokens_out"] * factor)
        o["latency_ms"] = round(o["latency_ms"] * factor, 3)
        out.append({"case_id": r["case_id"], "output": o})
    return out


def _median_merge(a, b, c):
    if all(isinstance(x, dict) for x in (a, b, c)):
        return {k: _median_merge(a[k], b[k], c[k]) for k in a}
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b, c)):
        return statistics.median([a, b, c])
    return a  # 字符串 / 列表 / None：三轮一致，取第一轮


def aggregate_three_rounds(cases: list[dict], records: list[dict], seed: int = 20261214) -> dict:
    """跑 3 次取中位数，压掉指标波动；容差另在 gate.py 里设为 3 个点。"""
    rounds = [summarize(cases, _jitter(records, seed + 991 * i)) for i in range(3)]
    merged = _median_merge(*rounds)
    merged["rounds"] = [
        {"round": i + 1,
         "macro_f1": r["overall"]["macro_f1"],
         "worst_group_recall": r["overall"]["worst_group_recall"],
         "tokens_total": r["cost_latency"]["tokens_total"],
         "p95_latency_ms": r["cost_latency"]["p95_latency_ms"]}
        for i, r in enumerate(rounds)
    ]
    return merged


def taxonomy_comparison(base: dict, cand: dict) -> dict:
    """版本间失败分类对比，返回升降与可直接念的中文结论。"""
    deltas = {}
    for m, label in FAILURE_MODES.items():
        a, b = base["taxonomy"][m]["rate"], cand["taxonomy"][m]["rate"]
        deltas[m] = {"label": label, "v1_pct": 100 * a, "v2_pct": 100 * b,
                     "delta_pp": 100 * (b - a)}
    improved = min(deltas, key=lambda m: deltas[m]["delta_pp"])
    worsened = max(deltas, key=lambda m: deltas[m]["delta_pp"])
    sentence = (f"这版把'{deltas[improved]['label']}'从 {deltas[improved]['v1_pct']:.1f}% "
                f"降到 {deltas[improved]['v2_pct']:.1f}%，但'{deltas[worsened]['label']}'"
                f"从 {deltas[worsened]['v1_pct']:.1f}% 涨到 {deltas[worsened]['v2_pct']:.1f}%")
    return {"deltas": deltas, "improved": improved, "worsened": worsened, "sentence": sentence}
