"""金标准用例生成器 + append-only SQLite 存储。

约定：
- cases 表只 INSERT，永不 UPDATE/DELETE；修正靠写入更高 revision 的新行，
  读取时按 case_id 取最大 revision。
- llm_calls / badcases / shadow_diffs / builds 同样只追加。
"""
from __future__ import annotations

import json
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SEED = 20261214
ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "harness.db"

# (key, 中文名, 条数, 该场景主要暴露的失败模式)
SCENARIOS = [
    ("S1", "条款引用问答", 40, ["WRONG_CITATION", "RETRIEVAL_MISS"]),
    ("S2", "人工转接触发", 36, ["MISSED_ESCALATION", "POLICY_MISREAD"]),
    ("S3", "结构化输出", 34, ["FORMAT_ERROR", "WRONG_CITATION"]),
    ("S4", "退款资格判定", 32, ["POLICY_MISREAD", "RETRIEVAL_MISS"]),
    ("S5", "多条款冲突", 30, ["POLICY_MISREAD", "WRONG_CITATION"]),
    ("S6", "账单争议澄清", 28, ["MISSED_ESCALATION", "FORMAT_ERROR"]),
]
SCENARIO_NAMES = {k: n for k, n, _, _ in SCENARIOS}

ACTION_LABELS = ["ANSWER", "ESCALATE", "REJECT", "CLARIFY"]

# 5 类失败 taxonomy（穷举且互斥：一条失败用例只归一类）
FAILURE_MODES = {
    "RETRIEVAL_MISS": "检索没召回",
    "WRONG_CITATION": "引用错",
    "FORMAT_ERROR": "格式错",
    "MISSED_ESCALATION": "该转人工没转",
    "POLICY_MISREAD": "政策理解错",
}

QUERY_TEMPLATES = [
    "订单 {oid} 的{biz}，条款 {cl} 是否适用？",
    "关于{biz}，我看到的条款是 {cl}，请给出结论。",
    "用户询问{biz}，金额 {amt} 元，需要引用 {cl}。",
    "{biz} 场景，凭证 {oid}，请核对 {cl} 后回答。",
    "重复咨询{biz}：{cl} 和 {oid} 冲突时以哪个为准？",
]
BIZ_WORDS = ["退款时效", "运费承担", "优惠券叠加", "跨境税费", "会员权益",
             "账单分期", "发票红冲", "质保范围", "支付失败", "重复扣款"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    """append-only 事件存储；所有修正都是追加新行。"""

    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cases (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                source TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                UNIQUE(case_id, revision)
            );
            CREATE TABLE IF NOT EXISTS llm_calls (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL UNIQUE,
                version TEXT NOT NULL,
                case_id TEXT NOT NULL,
                input_json TEXT NOT NULL,
                output_json TEXT NOT NULL,
                tokens INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                mode TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS badcases (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                case_id TEXT NOT NULL,
                version TEXT NOT NULL,
                failure_mode TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shadow_diffs (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                day INTEGER NOT NULL,
                case_id TEXT NOT NULL,
                divergent INTEGER NOT NULL,
                detail_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS builds (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                build_id TEXT NOT NULL UNIQUE,
                version TEXT NOT NULL,
                verdict TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    # ---------- 只追加的写入 ----------
    def append_case(self, case: dict, note: str = "") -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO cases(case_id,revision,source,payload_json,note,created_at)"
            " VALUES(?,?,?,?,?,?)",
            (case["case_id"], case["revision"], case["source"],
             json.dumps(case, ensure_ascii=False, sort_keys=True), note, now_iso()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def append_call(self, rec: dict, mode: str = "record") -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO llm_calls(call_id,version,case_id,input_json,output_json,"
            "tokens,latency_ms,mode,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (rec["call_id"], rec["version"], rec["case_id"],
             json.dumps(rec["input"], ensure_ascii=False, sort_keys=True),
             json.dumps(rec["output"], ensure_ascii=False, sort_keys=True),
             rec["output"]["tokens_in"] + rec["output"]["tokens_out"],
             rec["output"]["latency_ms"], mode, now_iso()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def append_badcase(self, event_id: str, case: dict, version: str, mode: str) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO badcases(event_id,case_id,version,failure_mode,payload_json,created_at)"
            " VALUES(?,?,?,?,?,?)",
            (event_id, case["case_id"], version, mode,
             json.dumps(case, ensure_ascii=False, sort_keys=True), now_iso()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def append_shadow_diff(self, event_id: str, day: int, case_id: str,
                           divergent: bool, detail: dict) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO shadow_diffs(event_id,day,case_id,divergent,detail_json,created_at)"
            " VALUES(?,?,?,?,?,?)",
            (event_id, day, case_id, int(divergent),
             json.dumps(detail, ensure_ascii=False, sort_keys=True), now_iso()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def append_build(self, build_id: str, version: str, verdict: str, metrics: dict) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO builds(build_id,version,verdict,metrics_json,created_at)"
            " VALUES(?,?,?,?,?)",
            (build_id, version, verdict,
             json.dumps(metrics, ensure_ascii=False, sort_keys=True), now_iso()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    # ---------- 读取（取每个 case_id 的最新 revision） ----------
    def load_cases(self, source: str | None = None) -> list[dict]:
        sql = "SELECT * FROM cases"
        params: tuple = ()
        if source:
            sql += " WHERE source=?"
            params = (source,)
        sql += " ORDER BY case_id, revision"
        latest: dict[str, dict] = {}
        for row in self.conn.execute(sql, params):
            latest[row["case_id"]] = json.loads(row["payload_json"])
        return [latest[k] for k in sorted(latest)]

    def count(self, table: str) -> int:
        allowed = {"cases", "llm_calls", "badcases", "shadow_diffs", "builds"}
        assert table in allowed
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _make_case(rng: random.Random, idx: int, scenario, source="golden",
               revision=1, derived_from=None) -> dict:
    skey, sname, _, modes = scenario
    primary = modes[0] if rng.random() < 0.72 else modes[1]
    exposures = {primary}
    if rng.random() < 0.18:
        exposures.add(modes[1] if primary == modes[0] else modes[0])
    hazard = {m: round(rng.random(), 6) for m in FAILURE_MODES}

    escalation_required = primary == "MISSED_ESCALATION"
    if escalation_required:
        gold_action = "ESCALATE"
    elif primary == "POLICY_MISREAD":
        gold_action = "ANSWER" if rng.random() < 0.6 else "REJECT"
    else:
        gold_action = rng.choices(["ANSWER", "REJECT", "CLARIFY"],
                                  weights=[0.58, 0.27, 0.15])[0]

    biz = rng.choice(BIZ_WORDS)
    clause = f"C-{rng.randint(1, 24):02d}"
    oid = f"OD{rng.randint(100000, 999999)}"
    query = rng.choice(QUERY_TEMPLATES).format(oid=oid, biz=biz, cl=clause,
                                               amt=rng.randint(20, 3000))
    trap = rng.random() < 0.15  # "看起来像 A 其实是 B" 的陷阱样本
    return {
        "case_id": f"{skey}-{idx:04d}" if source == "golden" else f"BF-{idx:04d}",
        "revision": revision,
        "source": source,
        "scenario": skey,
        "scenario_name": sname,
        "query": query,
        "gold_action": gold_action,
        "gold_citation": clause,
        "requires_format": (skey == "S3" or rng.random() < 0.30),
        "escalation_required": escalation_required,
        "trap": trap,
        "exposures": sorted(exposures),
        "hazard": hazard,
        "complexity": rng.randint(1, 5),
        "derived_from": derived_from,
    }


def generate_golden_cases(store: Store) -> list[dict]:
    """固定 seed 生成 200 条 / 6 组，覆盖 5 类失败模式；只追加落 sqlite。"""
    rng = random.Random(SEED)
    cases: list[dict] = []
    for scenario in SCENARIOS:
        for i in range(1, scenario[2] + 1):
            c = _make_case(rng, i, scenario)
            cases.append(c)
            store.append_case(c, note="golden seed=%d" % SEED)
    return cases


def make_smoke_cases(n: int = 20) -> list[dict]:
    """20 条独立冒烟用例（确定性 stub 真实调用用）。"""
    rng = random.Random(SEED + 77)
    out = []
    for i in range(1, n + 1):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        c = _make_case(rng, i, scenario, source="smoke")
        c["case_id"] = f"SM-{i:03d}"
        out.append(c)
    return out


def backflow_badcases(store: Store, failures: list[dict], version: str,
                      limit: int = 12) -> list[dict]:
    """线上 badcase -> 新用例：append-only 追加 badcases 事件 + cases 新行。"""
    rng = random.Random(SEED + 909)
    picked = failures[:limit]
    new_cases = []
    for i, f in enumerate(picked, 1):
        orig = f["case"]
        event_id = f"BC-{version}-{orig['case_id']}-{f['failure_mode']}"
        store.append_badcase(event_id, orig, version, f["failure_mode"])
        c = dict(orig)
        c.update({
            "case_id": f"BF-{i:04d}",
            "revision": 1,
            "source": "badcase_backflow",
            "derived_from": orig["case_id"],
            "query": orig["query"] + " [回流自线上 badcase]",
            "complexity": rng.randint(1, 5),
        })
        new_cases.append(c)
        store.append_case(c, note="backflow from " + orig["case_id"])
    return new_cases
