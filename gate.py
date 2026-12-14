"""CI 门禁：分层召回硬门禁 + macro-F1 + token/P95 预算 + 影子流量 3 天放行。

enforce() 真的返回 FAIL（不是只打印）；`python gate.py` 在退化时以退出码 1 拦住合并。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from cases import SCENARIOS, SEED, Store
from metrics import TOLERANCE_PP

ROOT = Path(__file__).resolve().parent
TOKEN_BUDGET_RATIO = 1.10       # 允许比基线多 10% token
LATENCY_BUDGET_RATIO = 1.10     # 允许比基线高 10% P95
SHADOW_DAYS = 3


def evaluate_gate(base: dict, cand: dict) -> dict:
    checks: list[dict] = []
    for skey, sname, _, _ in SCENARIOS:
        a = base["per_group"][skey]["recall"]
        b = cand["per_group"][skey]["recall"]
        drop_pp = (a - b) * 100
        checks.append({"rule": "分层召回门禁", "group": skey, "name": sname,
                       "v1": a, "v2": b, "drop_pp": drop_pp,
                       "limit_pp": TOLERANCE_PP, "ok": drop_pp <= TOLERANCE_PP})

    f1_drop_pp = (base["overall"]["macro_f1"] - cand["overall"]["macro_f1"]) * 100
    checks.append({"rule": "macro-F1 门禁", "v1": base["overall"]["macro_f1"],
                   "v2": cand["overall"]["macro_f1"], "drop_pp": f1_drop_pp,
                   "limit_pp": TOLERANCE_PP, "ok": f1_drop_pp <= TOLERANCE_PP})

    token_budget = round(base["cost_latency"]["tokens_total"] * TOKEN_BUDGET_RATIO)
    tokens = cand["cost_latency"]["tokens_total"]
    checks.append({"rule": "token 预算", "budget": token_budget, "v1": base["cost_latency"]["tokens_total"],
                   "v2": tokens, "ok": tokens <= token_budget})

    p95_budget = base["cost_latency"]["p95_latency_ms"] * LATENCY_BUDGET_RATIO
    p95 = cand["cost_latency"]["p95_latency_ms"]
    checks.append({"rule": "P95 延迟预算", "budget_ms": p95_budget,
                   "v1": base["cost_latency"]["p95_latency_ms"], "v2_ms": p95,
                   "ok": p95 <= p95_budget})

    reasons = [c for c in checks if not c["ok"]]
    ok = not reasons
    return {"ok": ok, "verdict": "PASS" if ok else "FAIL", "baseline": "v1",
            "candidate": "v2", "tolerance_pp": TOLERANCE_PP,
            "token_budget": token_budget, "p95_budget_ms": p95_budget,
            "checks": checks, "violations": reasons}


def enforce(result: dict) -> bool:
    """CI 真正调用的判定函数；退化时返回 False，不抛异常、不只是打印。"""
    return bool(result.get("ok"))


def shadow_traffic(store: Store, cassette, cases: list[dict], days: int = SHADOW_DAYS,
                   per_day: int = 40, base_version: str = "v1",
                   cand_version: str = "v2") -> dict:
    """新版本跑真实请求但不返回结果，只记录差异；连续 3 天无问题才允许切。"""
    day_rows = []
    consecutive = 0
    best_run = 0
    for day in range(1, days + 1):
        rng = random.Random(SEED + 555 * day)
        sample = rng.sample(cases, min(per_day, len(cases)))
        divergent = 0
        for c in sample:
            b = cassette.replay(c, base_version)["output"]
            n = cassette.replay(c, cand_version)["output"]
            keys = ("action", "citation", "format_ok", "failure_mode")
            diff = {k: {"v1": b[k], "v2": n[k]} for k in keys if b[k] != n[k]}
            if diff:
                divergent += 1
                store.append_shadow_diff(f"SH-{day}-{c['case_id']}", day,
                                         c["case_id"], True, diff)
        rate = divergent / len(sample)
        clean = rate <= TOLERANCE_PP / 100  # 差异率在 3 个点容差内才算"无问题"
        consecutive = consecutive + 1 if clean else 0
        best_run = max(best_run, consecutive)
        day_rows.append({"day": day, "requests": len(sample), "divergent": divergent,
                         "divergence_pct": 100 * rate, "clean": clean,
                         "consecutive_clean_days": consecutive})
    ready = best_run >= days
    return {"days": day_rows, "required_consecutive_clean_days": days,
            "tolerance_pp": TOLERANCE_PP, "max_consecutive_clean_days": best_run,
            "ready_to_cutover": ready,
            "verdict": "READY" if ready else "NOT_READY",
            "note": "影子流量不返回结果，只追加差异事件到 shadow_diffs 表"}


def main() -> int:
    p = ROOT / "results" / "metrics.json"
    if not p.exists():
        print("请先运行 python run.py 生成 results/metrics.json")
        return 2
    data = json.loads(p.read_text(encoding="utf-8"))
    g = data["gate_v2"]
    print(f"[CI GATE] candidate=v2 baseline=v1 verdict={g['verdict']}")
    for v in g["violations"]:
        if v["rule"] == "分层召回门禁":
            print(f"  FAIL 组 {v['group']} {v['name']}: recall {v['v1']*100:.2f}% -> "
                  f"{v['v2']*100:.2f}%, 跌 {v['drop_pp']:.2f} 点 (容差 {v['limit_pp']:.1f})")
        elif v["rule"] == "macro-F1 门禁":
            print(f"  FAIL macro-F1: {v['v1']:.4f} -> {v['v2']:.4f}, 跌 {v['drop_pp']:.2f} 点")
        elif v["rule"] == "token 预算":
            print(f"  FAIL token 预算: {v['v2']} > {v['budget']}")
        else:
            print(f"  FAIL P95 延迟预算: {v['v2_ms']:.3f}ms > {v['budget_ms']:.3f}ms")
    if not enforce(g):
        print("[CI GATE] 合并被阻断")
        return 1
    print("[CI GATE] 允许合并")
    return 0


if __name__ == "__main__":
    sys.exit(main())
