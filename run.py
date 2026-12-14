"""一键入口：录制 cassette -> 生成 200 条用例 -> 跑 v1/v2 -> 分层指标 -> 门禁 -> 影子流量 -> 回流 -> 冒烟。

    python run.py

零 pip 依赖、零联网、零 API key；固定 seed，结果可复现。
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

from cases import (FAILURE_MODES, SCENARIOS, SEED, Store, backflow_badcases,
                   generate_golden_cases, make_smoke_cases)
from cassette import (Cassette, VERSIONS, live_call, record_calls)
from gate import evaluate_gate, enforce, shadow_traffic
from metrics import aggregate_three_rounds, taxonomy_comparison

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LINES: list[str] = []


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def replay_all(cassette: Cassette, cases: list[dict], version: str) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    records = [cassette.replay(c, version) for c in cases]
    return records, time.perf_counter() - t0


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    emit("=" * 78)
    emit("P3 · Agent 回归测试台 / CI 门禁  —  python run.py")
    emit(f"Python {platform.python_version()} | seed={SEED} | 零 pip 依赖 / 零联网 / 零 API key")
    emit("=" * 78)

    store = Store()
    cases = generate_golden_cases(store)
    emit("\n[1] 金标准用例（append-only 落 sqlite，修正靠追加 revision）")
    emit(f"  共 {len(cases)} 条 / {len(SCENARIOS)} 组；陷阱样本 {sum(c['trap'] for c in cases)} 条；"
         f"cases 表累计 {store.count('cases')} 行")
    for skey, sname, _, modes in SCENARIOS:
        g = [c for c in cases if c["scenario"] == skey]
        emit(f"  {skey} {sname:<8} n={len(g):3d}  覆盖失败模式: {','.join(FAILURE_MODES[m] for m in modes)}")

    emit("\n[2] 录制 cassette（stub LLM 调用：输入 / 输出 / token 数 / 延迟）")
    emit(f"  v1 prompt: {VERSIONS['v1']['prompt_sentence']}")
    emit(f"  v2 prompt: {VERSIONS['v2']['prompt_sentence']}")
    rec_v1, live_v1_elapsed = record_calls("v1", cases, store)
    rec_v2, live_v2_elapsed = record_calls("v2", cases, store)
    smoke = make_smoke_cases(20)
    rec_smoke, _ = record_calls("v1", smoke, store, filename="smoke.json", mode="smoke_record")
    emit(f"  cassettes/v1.json={len(rec_v1)} 条, v2.json={len(rec_v2)} 条, "
         f"smoke.json={len(rec_smoke)} 条; llm_calls 表累计 {store.count('llm_calls')} 行")

    cassette = Cassette(["v1.json", "v2.json", "smoke.json"])
    replay_all(cassette, cases, "v1")  # 预热，避免首次导入/GC 污染墙钟测量
    v1_records, v1_replay_elapsed = replay_all(cassette, cases, "v1")
    v2_records, v2_replay_elapsed = replay_all(cassette, cases, "v2")
    emit("\n[3] 全量离线回放 200 条 & 回放 vs 模拟真实调用的耗时")
    emit(f"  v1 全量回放 200 条: {v1_replay_elapsed*1000:.3f} ms")
    emit(f"  v2 全量回放 200 条: {v2_replay_elapsed*1000:.3f} ms")
    emit(f"  v1 模拟真实调用(录制 200 条): {live_v1_elapsed*1000:.3f} ms")
    emit(f"  v2 模拟真实调用(录制 200 条): {live_v2_elapsed*1000:.3f} ms")
    speed_ratio = live_v1_elapsed / v1_replay_elapsed
    emit(f"  >>> 回放 vs 真实调用速度比: {speed_ratio:.1f}x  (回放零 token 费用)")

    emit("\n[4] 分层指标：跑 3 次取中位数，容差 3 个点（macro-F1 / recall / 混淆矩阵自实现）")
    base = aggregate_three_rounds(cases, v1_records, SEED)
    cand = aggregate_three_rounds(cases, v2_records, SEED)
    emit(f"  {'组':<16}{'n':>4}{'v1 macroF1':>13}{'v2 macroF1':>13}"
         f"{'v1 recall':>12}{'v2 recall':>12}{'recall 变化':>14}")
    for skey, sname, _, _ in SCENARIOS:
        a, b = base["per_group"][skey], cand["per_group"][skey]
        delta = (b["recall"] - a["recall"]) * 100
        emit(f"  {skey} {sname:<12}{a['n']:>4}{a['macro_f1']:>13.4f}{b['macro_f1']:>13.4f}"
             f"{pct(a['recall']):>12}{pct(b['recall']):>12}{delta:>+13.2f}pp")
    emit(f"  overall macro-F1: v1={base['overall']['macro_f1']:.4f} -> "
         f"v2={cand['overall']['macro_f1']:.4f}")
    emit(f"  最差组 recall: v1={base['overall']['worst_group']} {pct(base['overall']['worst_group_recall'])}"
         f" ; v2={cand['overall']['worst_group']} {pct(cand['overall']['worst_group_recall'])}")
    worst_key = cand["overall"]["worst_group"]
    cm = cand["per_group"][worst_key]["confusion_matrix"]
    emit(f"  混淆矩阵（v2 最差组 {worst_key}，行=金标准/列=预测）:")
    emit("        " + "".join(f"{l:>10}" for l in cm))
    for t, row in cm.items():
        emit(f"  {t:<8}" + "".join(f"{row[p]:>10}" for p in cm))

    emit("\n[5] 失败分类 taxonomy 5 类（版本间对比）")
    tax = taxonomy_comparison(base, cand)
    for m, d in tax["deltas"].items():
        emit(f"  {d['label']:<10} v1={d['v1_pct']:>6.2f}%  v2={d['v2_pct']:>6.2f}%  "
             f"变化 {d['delta_pp']:+.2f}pp")
    emit("  >>> " + tax["sentence"])

    emit("\n[6] 成本与延迟也进 CI（token / P95 预算表）")
    cl1, cl2 = base["cost_latency"], cand["cost_latency"]
    emit(f"  token 总计   预算={base['cost_latency']['tokens_total']*1.10:>8.0f}  "
         f"v1={cl1['tokens_total']:>7}  v2={cl2['tokens_total']:>7}")
    emit(f"  P95 延迟(ms) 预算={cl1['p95_latency_ms']*1.10:>8.3f}  "
         f"v1={cl1['p95_latency_ms']:>7.3f}  v2={cl2['p95_latency_ms']:>7.3f}")
    emit(f"  token in/out  v1={cl1['tokens_in']}/{cl1['tokens_out']}  "
         f"v2={cl2['tokens_in']}/{cl2['tokens_out']}  "
         f"均值延迟 v1={cl1['mean_latency_ms']:.3f}ms v2={cl2['mean_latency_ms']:.3f}ms")

    emit("\n[7] 门禁判定（退化真的返回 FAIL 并拦住 v2 合并）")
    gate = evaluate_gate(base, cand)
    emit(f"  baseline=v1  candidate=v2  容差={gate['tolerance_pp']:.1f} 个点")
    for c in gate["checks"]:
        if c["rule"] == "分层召回门禁":
            change = (f"跌 {c['drop_pp']:.2f} 点" if c["drop_pp"] >= 0
                      else f"升 {-c['drop_pp']:.2f} 点")
            emit(f"  [{'PASS' if c['ok'] else 'FAIL'}] 组 {c['group']} {c['name']}: "
                 f"{change} (容差 {c['limit_pp']:.1f})")
        elif c["rule"] == "macro-F1 门禁":
            emit(f"  [{'PASS' if c['ok'] else 'FAIL'}] macro-F1 跌 {c['drop_pp']:.2f} 点")
        elif c["rule"] == "token 预算":
            emit(f"  [{'PASS' if c['ok'] else 'FAIL'}] token {c['v2']} / 预算 {c['budget']}")
        else:
            emit(f"  [{'PASS' if c['ok'] else 'FAIL'}] P95 {c['v2_ms']:.3f}ms / "
                 f"预算 {c['budget_ms']:.3f}ms")
    emit(f"  >>> GATE(v2) = {gate['verdict']} ; enforce() -> {enforce(gate)}")
    for v in gate["violations"]:
        if v["rule"] == "分层召回门禁":
            emit(f"  >>> 拦截原因: 组 {v['group']} {v['name']} recall 从 "
                 f"{pct(v['v1'])} 跌到 {pct(v['v2'])}，跌 {v['drop_pp']:.2f} 点")
        elif v["rule"] == "macro-F1 门禁":
            emit(f"  >>> 拦截原因: 整体 macro-F1 跌 {v['drop_pp']:.2f} 点")
        elif v["rule"] == "token 预算":
            emit(f"  >>> 拦截原因: token {v['v2']} 超预算 {v['budget']}")
        else:
            emit(f"  >>> 拦截原因: P95 延迟 {v['v2_ms']:.3f}ms 超预算 {v['budget_ms']:.3f}ms")
    if not enforce(gate):
        emit("  >>> BLOCK MERGE: v2 不允许合并")

    emit("\n[8] 影子流量：新版本跑真实请求但不返回结果，只记录差异，连续 3 天无问题才允许切")
    shadow = shadow_traffic(store, cassette, cases)
    for d in shadow["days"]:
        emit(f"  day{d['day']}: 请求 {d['requests']} 条, 差异 {d['divergent']} 条, "
             f"差异率 {d['divergence_pct']:.2f}%, 连续干净 {d['consecutive_clean_days']} 天, "
             f"{'clean' if d['clean'] else 'NOT clean'}")
    emit(f"  >>> 影子流量判定: {shadow['verdict']} "
         f"(最长连续干净 {shadow['max_consecutive_clean_days']}/{shadow['required_consecutive_clean_days']} 天) "
         f"; shadow_diffs 表累计 {store.count('shadow_diffs')} 行")

    emit("\n[9] 用例回流闭环：线上 badcase 自动转新用例（append-only）")
    new_cases = backflow_badcases(store, cand["failures"], "v2")
    emit(f"  从 v2 失败用例回流 {len(new_cases)} 条新用例；badcases 表累计 "
         f"{store.count('badcases')} 行，cases 表累计 {store.count('cases')} 行")
    emit(f"  下轮构建待纳入用例: {len(store.load_cases('badcase_backflow'))} 条；"
         f"修正靠追加 revision，不 UPDATE/DELETE")

    emit("\n[10] 20 条真实调用冒烟测试（确定性 stub；回放会失真所以补这一组）")
    t0 = time.perf_counter()
    smoke_replays = [cassette.replay(c, "v1") for c in smoke]
    smoke_replay_elapsed = time.perf_counter() - t0
    t0 = time.perf_counter()
    smoke_live = [live_call(c, "v2") for c in smoke]  # 线上已是新 prompt
    smoke_live_elapsed = time.perf_counter() - t0
    drift = 0
    for c, rep, lv in zip(smoke, smoke_replays, smoke_live):
        keys = ("action", "citation", "format_ok", "failure_mode")
        if any(rep["output"][k] != lv["output"][k] for k in keys):
            drift += 1
    emit(f"  回放 20 条: {smoke_replay_elapsed*1000:.3f} ms ; "
         f"真实 stub 调用 20 条: {smoke_live_elapsed*1000:.3f} ms ; "
         f"速度比 {smoke_live_elapsed/smoke_replay_elapsed:.1f}x")
    emit(f"  cassette 漂移: {drift}/{len(smoke)} 条回放输出与真实调用不一致 "
         f"-> {'需要重录 cassette（回放确实会失真）' if drift else 'cassette 仍新鲜'}")
    emit(f"  结论: 200 条全量走回放保确定性/速度，20 条走真实调用做失真哨兵")

    emit("\n" + "=" * 78)
    emit(f"DONE  |  GATE(v2)={gate['verdict']}  |  影子流量={shadow['verdict']}  |  "
         f"回放速度比={speed_ratio:.1f}x  |  最差组 recall={pct(cand['overall']['worst_group_recall'])}")
    emit("=" * 78)

    payload = {
        "meta": {"command": "python run.py", "python": platform.python_version(),
                 "seed": SEED, "n_cases": len(cases), "n_scenarios": len(SCENARIOS),
                 "n_smoke": len(smoke), "deps": "stdlib + sqlite3 only"},
        "cases": {"distribution": {s[0]: sum(c["scenario"] == s[0] for c in cases)
                                   for s in SCENARIOS},
                  "trap_cases": sum(c["trap"] for c in cases),
                  "sqlite_rows": store.count("cases")},
        "cassettes": {"v1": len(rec_v1), "v2": len(rec_v2), "smoke": len(rec_smoke),
                      "llm_call_rows": store.count("llm_calls")},
        "speed": {"v1_record_200_s": live_v1_elapsed, "v1_replay_200_s": v1_replay_elapsed,
                  "v2_replay_200_s": v2_replay_elapsed,
                  "replay_vs_live_ratio": speed_ratio,
                  "smoke_replay_20_s": smoke_replay_elapsed,
                  "smoke_live_20_s": smoke_live_elapsed,
                  "smoke_ratio": smoke_live_elapsed / smoke_replay_elapsed},
        "v1": base, "v2": cand, "taxonomy_comparison": tax,
        "gate_v2": gate, "shadow": shadow,
        "backflow": {"new_cases": len(new_cases),
                     "pending": len(store.load_cases("badcase_backflow")),
                     "badcase_rows": store.count("badcases")},
        "smoke": {"n": len(smoke), "drift": drift},
    }
    (RESULTS / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "run_output.md").write_text(
        "# 实跑输出（python run.py）\n\n```text\n" + "\n".join(LINES) + "\n```\n",
        encoding="utf-8")
    with (RESULTS / "build_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"version": "v2", "verdict": gate["verdict"],
                             "macro_f1": cand["overall"]["macro_f1"],
                             "worst_group_recall": cand["overall"]["worst_group_recall"],
                             "tokens_total": cl2["tokens_total"],
                             "p95_latency_ms": cl2["p95_latency_ms"]},
                            ensure_ascii=False, sort_keys=True) + "\n")
    store.append_build(f"build-v2-{SEED}", "v2", gate["verdict"],
                       {"macro_f1": cand["overall"]["macro_f1"],
                        "tokens_total": cl2["tokens_total"]})
    print(f"\n结果已写入 {RESULTS / 'metrics.json'} 与 {RESULTS / 'run_output.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
