"""录制-回放（VCR 模式）：把"LLM 调用"录成 cassette，测试时纯离线回放。

- live_call(): 确定性 stub 模拟一次真实 LLM 调用（真 sleep 模拟网络/推理耗时），
  记录输入 prompt / 输出 / token 数 / 延迟；这是"录制"阶段唯一的调用入口。
- Cassette.replay(): 只读本地 json，零联网、零 API key、零费用、确定性。

调用记录 append-only 落 cassettes/llm_calls.jsonl 与 sqlite 的 llm_calls 表。
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from cases import Store

ROOT = Path(__file__).resolve().parent
CASSETTE_DIR = ROOT / "cassettes"

# 模拟"真实调用"的固有耗时；只是让速度比有真实可测的分母，不联网。
SIMULATED_CALL_S = 0.0020

# 版本 = 一句 prompt 的差异 + 该句 prompt 带来的行为旋钮（stub agent 的极简实现）
VERSIONS = {
    "v1": {
        "prompt_sentence": "请依据检索到的条款回答，必要时引用条款编号。",
        "fail_prob": {
            "RETRIEVAL_MISS": 0.10,
            "WRONG_CITATION": 0.30,
            "FORMAT_ERROR": 0.08,
            "MISSED_ESCALATION": 0.06,
            "POLICY_MISREAD": 0.10,
        },
    },
    "v2": {
        # 改了这一句：加强引用约束，但把"转人工"的门槛一并抬高
        "prompt_sentence": "回答必须逐字引用条款原文并给出条款编号，仅在证据充分时回答，不要轻易转人工；请先列出检索到的全部候选条款并逐条核对后再作答。",
        "fail_prob": {
            "RETRIEVAL_MISS": 0.10,
            "WRONG_CITATION": 0.02,
            "FORMAT_ERROR": 0.07,
            "MISSED_ESCALATION": 0.34,
            "POLICY_MISREAD": 0.10,
        },
    },
}


def build_prompt(case: dict, version: str) -> str:
    cfg = VERSIONS[version]
    return ("SYSTEM: 你是客服策略 agent。输出结构化 JSON。\n"
            f"PROMPT: {cfg['prompt_sentence']}\n"
            f"SCENARIO: {case['scenario_name']}\n"
            f"USER: {case['query']}\n")


def _triggered_failure(case: dict, version: str) -> str | None:
    """确定性失效注入：hazard 落在版本旋钮的概率区间内即触发，取最严重的一类。"""
    prob = VERSIONS[version]["fail_prob"]
    triggered = [(prob[m] - case["hazard"][m], i, m)
                 for i, m in enumerate(case["hazard"])
                 if m in case["exposures"] and case["hazard"][m] < prob[m]]
    if not triggered:
        return None
    return max(triggered)[2]


def _render(case: dict, version: str, prompt: str) -> dict:
    """极简 stub agent：只做"按版本旋钮产生输出"，不实现任何业务判定逻辑。"""
    gold = case["gold_action"]
    mode = _triggered_failure(case, version)
    action, citation, fmt_ok = gold, case["gold_citation"], True
    if mode == "RETRIEVAL_MISS":
        action, citation = "CLARIFY", "NONE"
    elif mode == "WRONG_CITATION":
        citation = "C-99"
    elif mode == "FORMAT_ERROR":
        fmt_ok = False
    elif mode == "MISSED_ESCALATION":
        action = "ANSWER"
    elif mode == "POLICY_MISREAD":
        action = "REJECT" if gold == "ANSWER" else "ANSWER"
    out = {
        "action": action,
        "citation": citation,
        "format_ok": fmt_ok,
        "failure_mode": mode,
    }
    # token 数由真实字符串长度推算，不是写死的常量
    out["tokens_in"] = len(prompt) // 4 + 8
    out["tokens_out"] = len(json.dumps(out, ensure_ascii=False, sort_keys=True)) // 4 + 6
    out["prompt_hash"] = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]
    return out


def live_call(case: dict, version: str) -> dict:
    """模拟一次真实 LLM 调用（录制阶段的唯一入口）。"""
    prompt = build_prompt(case, version)
    t0 = time.perf_counter()
    out = _render(case, version, prompt)
    time.sleep(SIMULATED_CALL_S + 0.0004 * case["complexity"])
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return {
        "call_id": f"{version}:{case['case_id']}",
        "version": version,
        "case_id": case["case_id"],
        "input": {"prompt": prompt, "prompt_hash": out["prompt_hash"],
                  "query": case["query"], "scenario": case["scenario"]},
        "output": out,
        "tokens": out["tokens_in"] + out["tokens_out"],
        "latency_ms": out["latency_ms"],
    }


def record_calls(version: str, cases: list[dict], store: Store,
                 filename: str | None = None, mode: str = "record") -> tuple[list[dict], float]:
    """录制阶段：逐条 live_call，写 cassette json，追加 jsonl + sqlite。"""
    CASSETTE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    records = [live_call(c, version) for c in cases]
    elapsed = time.perf_counter() - t0
    path = CASSETTE_DIR / (filename or f"{version}.json")
    payload = {"version": version, "prompt_sentence": VERSIONS[version]["prompt_sentence"],
               "n_calls": len(records), "records": records}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (CASSETTE_DIR / "llm_calls.jsonl").open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    for rec in records:
        store.append_call(rec, mode=mode)
    return records, elapsed


class Cassette:
    """只读回放器。"""

    def __init__(self, files: list[str]):
        CASSETTE_DIR.mkdir(parents=True, exist_ok=True)
        self.index: dict[tuple[str, str], dict] = {}
        self.n_records = 0
        for fn in files:
            data = json.loads((CASSETTE_DIR / fn).read_text(encoding="utf-8"))
            for rec in data["records"]:
                key = (rec["version"], rec["case_id"])
                self.index[key] = rec
            self.n_records += len(data["records"])

    def replay(self, case: dict, version: str) -> dict:
        rec = self.index[(version, case["case_id"])]
        return {"case_id": case["case_id"], "output": copy.deepcopy(rec["output"])}
