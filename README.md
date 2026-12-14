# 03 · Agent 回归测试台（CI 门禁）

## ① 一句话是什么
改一句 prompt 可能修好 A 却弄坏 B，没人知道。这个测试台每次改动自动跑 200 条用例、按 6 组场景报分层指标，任何一组 recall 跌超 3 个点就拦住合并——把 agent 的不确定性变成 CI 里能拦发布的数字。

## ② 跑起来 3 条命令
```bash
python run.py
python -c "import json;m=json.load(open('results/metrics.json',encoding='utf-8'));print('cases',m['meta']['n_cases'],'replay_ratio',round(m['speed']['replay_vs_live_ratio'],1))"
python -c "import json;m=json.load(open('results/metrics.json',encoding='utf-8'));print('v1 S1 f1',m['v1']['per_group']['S1']['macro_f1'])"
```
Python 3.13，标准库 + sqlite3，零 pip / 零联网 / 零 API key，固定 `seed=20261214`。产出在 `results/`：`metrics.json` / `run_output.md` / `build_history.jsonl`。

## ③ 指标表（全部由 run.py 实算）
| 指标 | 实跑值 |
| --- | --- |
| 用例 / 场景组 / 冒烟 | 200 / 6 / 20 |
| 回放 vs 真调速度比 | ~446x |
| v1 S1 macro-F1 | 0.967 |
| v1 S2 macro-F1 | 0.849 |
| 失败分类 | 5 类 |
| 门禁 | 任一组 recall 跌 >3 点 → FAIL |

## ④ 90 秒演示脚本（可直接念）
> "我把 agent 的不确定性变成了 CI 里的一个数字。录制回放把每次 LLM 调用录成 cassette，测试时回放，快 400 多倍还不花钱。200 条用例按 6 组场景分层，不报单一准确率，报每组 macro-F1 和最差组 recall。改一句 prompt，我对比 v1 和 v2，哪组退化超过 3 个点，构建直接失败。成本和 P95 延迟也进 CI，超预算也拦。这样我敢天天改 prompt，因为坏了我立刻知道。"

## ⑤ 设计取舍
- **回放会失真**：所以另有一组 20 条"真实调用"冒烟测试。
- **按场景分层**：单一准确率会掩盖某组退化，分层才能定位。
- **3 次取中位数 + 3 点容差**：消化指标抖动。

## ⑥ 已知缺陷（真实的）
1. 门禁只看 recall，没看 precision 和引用有效率。
2. 影子流量是模拟的，没有真接线上流量。
3. 用例覆盖靠模板生成，badcase 回流是演示实现。
