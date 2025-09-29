from flask import Flask, render_template, jsonify, request
import sqlite3
import threading
import time
import logging
import os
import json
try:
    from tqdm import tqdm  # type: ignore
except Exception:
    # Fallback shim if tqdm isn't available
    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        return iterable if iterable is not None else range(total or 0)

from inference_engine import get_engine
from config_loader import get_default_engine, get_default_eval_engine, get_generation_defaults, set_generation_overrides, clear_generation_overrides
from logging_utils import setup_logging
from services import (
    rephrase,
    evaluate,
    evaluate_with_llm,
    generate_hint_with_llm,
    generate_answer_for_evaluation,
    generate_hint,
    evaluate_rephrasing_output,
    evaluate_hint_output,
    set_reasoning_mode,
)
from models import (
    RephraseRequest,
    EvaluationRequest,
    HintRequest,
    ErrorType,
    HintLevel,
    RephrasingEvaluationRequest,
    HintsEvaluationRequest,
)

app = Flask(__name__)

# Run/stop flags
_BENCHMARK_RUNNING = False
_STOP_REQUESTED = False

# Database path (anchor to this file's directory to avoid CWD confusion)
_HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_HERE, 'benchmark_results.db')

# Suppress noisy GET request logs from werkzeug while keeping other logs
class _SuppressGetRequestLogs(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        # Drop common werkzeug access log lines for GET requests
        return not ("GET /" in msg or ' "GET ' in msg)

# Attach filter once
try:
    _wz = logging.getLogger('werkzeug')
    # Avoid duplicate filters if reloader runs
    if not any(isinstance(f, _SuppressGetRequestLogs) for f in getattr(_wz, 'filters', [])):
        _wz.addFilter(_SuppressGetRequestLogs())
except Exception:
    pass


def _get_conn():
    """Open a SQLite connection configured for concurrent reads via WAL."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
    except Exception:
        pass
    return conn

# Expected test_cases schema columns (used by /api/debug/schema)
EXPECTED_COLUMNS = [
    'id', 'category', 'case_id', 'given_prompt', 'gen_prompt', 'eval_prompt',
    'result', 'score', 'error_flag', 'created_at', 'run_id', 'gen_raw', 'eval_raw'
]

def init_db(reset: bool = False) -> None:
    """Create database and tables; perform simple migrations for missing columns."""
    if reset and os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
        except Exception:
            pass
    conn = _get_conn()
    c = conn.cursor()
    # Core tables
    c.execute("""
        CREATE TABLE IF NOT EXISTS test_cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            case_id INTEGER,
            given_prompt TEXT,
            gen_prompt TEXT,
            eval_prompt TEXT,
            result TEXT,
            score REAL,
            error_flag INTEGER,
            created_at TEXT,
            run_id INTEGER,
            gen_raw TEXT,
            eval_raw TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT,
            ended_at TEXT,
            gen_engine TEXT,
            eval_engine TEXT,
            categories TEXT,
            gen_params TEXT,
            reasoning INTEGER,
            reset_db INTEGER,
            status TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS run_progress (
            run_id INTEGER,
            category TEXT,
            completed INTEGER,
            total INTEGER,
            PRIMARY KEY (run_id, category)
        )
    """)
    # Migrations: add columns if missing
    try:
        c.execute("PRAGMA table_info(test_cases)")
        cols = {r[1] for r in c.fetchall()}
        add_cols = []
        if 'run_id' not in cols:
            add_cols.append(("ALTER TABLE test_cases ADD COLUMN run_id INTEGER",))
        if 'gen_prompt' not in cols:
            add_cols.append(("ALTER TABLE test_cases ADD COLUMN gen_prompt TEXT",))
        if 'eval_prompt' not in cols:
            add_cols.append(("ALTER TABLE test_cases ADD COLUMN eval_prompt TEXT",))
        if 'gen_raw' not in cols:
            add_cols.append(("ALTER TABLE test_cases ADD COLUMN gen_raw TEXT",))
        if 'eval_raw' not in cols:
            add_cols.append(("ALTER TABLE test_cases ADD COLUMN eval_raw TEXT",))
        for (stmt,) in add_cols:
            try:
                c.execute(stmt)
            except Exception:
                pass
    except Exception:
        pass
    conn.commit()
    conn.close()

def validate_schema() -> bool:
    """Return True if the test_cases table has all expected columns."""
    try:
        conn = _get_conn(); c = conn.cursor()
        c.execute("PRAGMA table_info(test_cases)")
        cols = {r[1] for r in c.fetchall()}
        conn.close()
        return set(EXPECTED_COLUMNS).issubset(cols)
    except Exception:
        return False

def ensure_db_ready() -> None:
    """Ensure DB exists and schema is present."""
    init_db(reset=False)

# Ensure DB is ready on import (Flask 3 removed before_first_request)
try:
    ensure_db_ready()
except Exception:
    pass

def insert_test_case(
    category,
    case_id,
    given_prompt,
    gen_prompt,
    eval_prompt,
    result,
    score,
    *,
    error_flag: bool = False,
    run_id: int | None = None,
    gen_raw: str | None = None,
    eval_raw: str | None = None,
) -> None:
    from datetime import datetime
    ts = datetime.utcnow().isoformat()
    conn = _get_conn(); c = conn.cursor()
    c.execute(
        """
        INSERT INTO test_cases (
            category, case_id, given_prompt, gen_prompt, eval_prompt,
            result, score, error_flag, created_at, run_id, gen_raw, eval_raw
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (category, case_id, given_prompt, gen_prompt, eval_prompt,
         result, score, 1 if error_flag else 0, ts, run_id, gen_raw, eval_raw)
    )
    conn.commit(); conn.close()

def update_progress(run_id: int, category, completed, total):
    # Clamp completed to total to avoid percentages > 100%
    if total is None or total < 0:
        total = 0
    if completed is None:
        completed = 0
    completed = min(completed, total)
    conn = _get_conn()
    c = conn.cursor()
    # Use proper UPSERT on unique category
    c.execute("""
        INSERT INTO run_progress (run_id, category, completed, total)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(run_id, category) DO UPDATE SET
            completed=excluded.completed,
            total=excluded.total
    """, (run_id, category, completed, total))
    conn.commit()
    conn.close()

def get_progress(run_id: int | None = None):
    ensure_db_ready()
    conn = _get_conn()
    c = conn.cursor()
    if run_id is None:
        # Use the latest running or last run
        c.execute("SELECT id FROM runs WHERE status='running' ORDER BY id DESC LIMIT 1")
        row = c.fetchone()
        if row:
            run_id = row[0]
        else:
            c.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1")
            row = c.fetchone()
            run_id = row[0] if row else None
    if run_id is not None:
        c.execute("SELECT category, completed, total FROM run_progress WHERE run_id=?", (run_id,))
        progress = {row[0]: {'completed': row[1], 'total': row[2]} for row in c.fetchall()}
    else:
        progress = {}
    conn.close()
    return progress, run_id

def query_test_cases(category=None, errored=None, min_score=None, max_score=None,
                     search: str | None = None, start: str | None = None, end: str | None = None,
                     sort: str = "id", order: str = "desc", page: int = 1, page_size: int = 200, run_id: int | None = None):
    ensure_db_ready()
    conn = _get_conn()
    c = conn.cursor()
    clauses = []
    params = []
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(run_id)
    if category:
        clauses.append("category = ?")
        params.append(category)
    if errored is not None:
        clauses.append("error_flag = ?")
        params.append(1 if errored else 0)
    if min_score is not None:
        clauses.append("(score IS NOT NULL AND score >= ?)")
        params.append(min_score)
    if max_score is not None:
        clauses.append("(score IS NOT NULL AND score <= ?)")
        params.append(max_score)
    if search:
        clauses.append("(given_prompt LIKE ? OR gen_prompt LIKE ? OR eval_prompt LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like, like])
    if start:
        clauses.append("created_at >= ?")
        params.append(start)
    if end:
        clauses.append("created_at <= ?")
        params.append(end)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    # Validate sort/order
    sortable = {"id","category","case_id","score","created_at"}
    sort_col = sort if sort in sortable else "id"
    sort_dir = "ASC" if str(order).lower() == "asc" else "DESC"
    # Pagination
    page = max(1, int(page or 1))
    page_size = max(1, min(1000, int(page_size or 200)))
    offset = (page - 1) * page_size
    q = f"SELECT id, category, case_id, given_prompt, result, score, error_flag, created_at FROM test_cases{where} ORDER BY {sort_col} {sort_dir} LIMIT ? OFFSET ?"
    c.execute(q, params + [page_size, offset])
    rows = c.fetchall()
    # total count for pagination
    c.execute(f"SELECT COUNT(*) FROM test_cases{where}", params)
    total = c.fetchone()[0]
    conn.close()
    return rows, total

def get_case_detail(case_id: int):
    ensure_db_ready()
    conn = _get_conn()
    c = conn.cursor()
    c.execute("SELECT * FROM test_cases WHERE id=?", (case_id,))
    row = c.fetchone()
    conn.close()
    return row

def _beautify(text: str) -> str:
    return (text or '').replace('\n', ' ').replace('\r', ' ').strip()

def run_benchmark(gen_kind: str | None = None, eval_kind: str | None = None, *, categories=None, reset_db: bool = False, reasoning: bool = False):
    """Run benchmark categories streaming results into SQLite.

    - gen_kind/eval_kind default to configured engines if not provided.
    - categories: iterable of category names to run; default runs all.
    - reset_db: when True, reset SQLite database first.
    """
    global _BENCHMARK_RUNNING, _STOP_REQUESTED
    if _BENCHMARK_RUNNING:
        logging.getLogger("benchmark_web").warning("Benchmark already running")
        return

    setup_logging()
    log = logging.getLogger("benchmark_web")
    init_db(reset=reset_db)
    if not validate_schema():
        log.warning("Schema mismatch detected; reinitializing database.")
        init_db(reset=True)

    # Force llama as the executing engine when not explicitly provided
    gen_kind = gen_kind or get_default_engine() or 'llama'
    eval_kind = eval_kind or get_default_eval_engine() or gen_kind

    try:
        engine = get_engine(gen_kind)
        eval_engine = get_engine(eval_kind)
    except Exception as e:
        log.error("Failed to initialize engines: %s", e)
        return

    log.info(
        "Running web benchmark with engine=%s (%s) eval=%s (%s)",
        gen_kind,
        engine.__class__.__name__,
        eval_kind,
        eval_engine.__class__.__name__,
    )
    if gen_kind == 'llama' and engine.__class__.__name__ != 'LlamaCppEngine':
        log.warning("Requested llama engine but actual class is %s", engine.__class__.__name__)

    cats = set(categories or ["evaluation", "rephrasing", "hints"])
    _STOP_REQUESTED = False
    _BENCHMARK_RUNNING = True

    # Apply reasoning mode globally for services during this run
    try:
        set_reasoning_mode(bool(reasoning))
    except Exception:
        pass

    def _should_stop():
        return _STOP_REQUESTED

    # Create run record
    from datetime import datetime
    run_id = None
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("""
            INSERT INTO runs (started_at, gen_engine, eval_engine, categories, gen_params, reasoning, reset_db, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'running')
        """, (
            datetime.utcnow().isoformat(), gen_kind, eval_kind,
            json.dumps(sorted(list(cats))), json.dumps(get_generation_defaults()),
            1 if reasoning else 0, 1 if reset_db else 0,
        ))
        run_id = c.lastrowid
        conn.commit()
        conn.close()
    except Exception as e:
        log.exception("Failed to create run record: %s", e)

    # Evaluation category (use LLM evaluator to execute engine and capture prompt/raw)
    if "evaluation" in cats and not _should_stop():
        log.info("[evaluation] Starting category run…")
        try:
            data = load_jsonl("datasets/evaluation_1000.jsonl")
        except FileNotFoundError:
            log.error("Evaluation dataset not found.")
            data = []
        total = len(data)
        if run_id:
            update_progress(run_id, "evaluation", 0, total)
        iterator = enumerate(data)
        try:
            iterator = enumerate(tqdm(data, total=total, desc="evaluation"))
        except Exception:
            pass
        for i, item in iterator:
            if _should_stop():
                break
            try:
                # Step 1: Generate an answer with LLM so we exercise generation
                q = item.get("question", "")
                gen = generate_answer_for_evaluation(q, engine, debug=True)
                # Step 2: Evaluate that generated answer with LLM evaluator
                req = EvaluationRequest(question=q, answer=gen.get("answer",""), expected=item.get("expected_answer", ""))
                resp = evaluate_with_llm(req, eval_engine, debug=True)
                eval_prompt = ""
                eval_raw = None
                if resp.markdown_feedback and "[debug]" in resp.markdown_feedback:
                    try:
                        dbg = resp.markdown_feedback.split("[debug] prompt=<<<")[1]
                        eval_prompt = _beautify(dbg.split(">>>")[0])
                        if " raw=<<<" in dbg:
                            eval_raw = dbg.split(" raw=<<<")[1].split(">>>")[0]
                    except Exception:
                        eval_prompt = "(parse-error)"
                is_correct = bool(resp.is_correct)
                beautified_prompt = _beautify(req.question)
                insert_test_case(
                    "evaluation",
                    i + 1,
                    beautified_prompt,
                    _beautify(gen.get("prompt","")) or "(llm)",
                    eval_prompt or "(llm)",
                    "ok" if is_correct else "fail",
                    1 if is_correct else 0,
                    error_flag=False,
                    run_id=run_id,
                    gen_raw=gen.get("raw"),
                    eval_raw=eval_raw,
                )
            except Exception as e:
                log.exception("Error processing evaluation case %d: %s", i + 1, e)
                insert_test_case(
                    "evaluation",
                    i + 1,
                    _beautify(item.get("question", "")),
                    "",
                    "ERROR",
                    f"exception:{e}",
                    0,
                    error_flag=True,
                    run_id=run_id,
                )
            if run_id:
                update_progress(run_id, "evaluation", i + 1, total)
            # Periodic console progress
            if (i + 1) % 50 == 0 or (i + 1) == total:
                log.info("[evaluation] %d/%d processed", i + 1, total)
            time.sleep(0.01)
        log.info("[evaluation] Completed: %d cases", total)

    # Rephrasing category
    if "rephrasing" in cats and not _should_stop():
        log.info("[rephrasing] Starting category run…")
        try:
            data = load_jsonl("datasets/rephrasing_1000.jsonl")
        except FileNotFoundError:
            log.error("Rephrasing dataset not found.")
            data = []
        total = len(data)
        if run_id:
            update_progress(run_id, "rephrasing", 0, total)
        iterator = enumerate(data)
        try:
            iterator = enumerate(tqdm(data, total=total, desc="rephrasing"))
        except Exception:
            pass
        for i, item in iterator:
            if _should_stop():
                break
            try:
                req = RephraseRequest(
                    sentence=item.get("sentence", ""),
                    banned=item.get("avoid", []),
                    n_alternatives=3,
                )
                resp = rephrase(req, engine, debug=True)
                if resp.alternatives:
                    eval_req = RephrasingEvaluationRequest(
                        original_sentence=item.get("sentence", ""),
                        banned=item.get("avoid", []),
                        alternatives=[alt.text for alt in resp.alternatives],
                    )
                    eval_resp = evaluate_rephrasing_output(eval_req, eval_engine, debug=True)
                    beautified_given = _beautify(req.sentence)
                    gen_prompt = _beautify(resp.engine_metadata.get("prompt", ""))
                    # capture raw LLM outputs if available in metadata
                    gen_raw = None
                    try:
                        raws = resp.engine_metadata.get("raw_outputs") if hasattr(resp, 'engine_metadata') else None
                        if isinstance(raws, list):
                            gen_raw = json.dumps(raws, ensure_ascii=False)
                    except Exception:
                        gen_raw = None
                    eval_prompt = ""
                    eval_raw = None
                    if hasattr(eval_resp, 'observations') and "[debug]" in eval_resp.observations:
                        try:
                            debug_part = eval_resp.observations.split("[debug] prompt=<<<")[1].split(">>>")[0]
                            eval_prompt = _beautify(debug_part)
                            # also try to capture raw evaluation response after raw=
                            if " raw=<<<" in eval_resp.observations:
                                raw_part = eval_resp.observations.split(" raw=<<<")[1].split(">>>")[0]
                                eval_raw = raw_part
                        except Exception:
                            eval_prompt = "(parse-error)"
                    insert_test_case(
                        "rephrasing",
                        i + 1,
                        beautified_given,
                        gen_prompt,
                        eval_prompt,
                        f"{eval_resp.global_score}",
                        float(eval_resp.global_score or 0),
                        error_flag=False,
                        run_id=run_id,
                        gen_raw=gen_raw,
                        eval_raw=eval_raw,
                    )
                else:
                    insert_test_case(
                        "rephrasing",
                        i + 1,
                        _beautify(item.get("sentence", "")),
                        "",
                        "(no alternatives)",
                        "0",
                        0,
                        error_flag=True,
                        run_id=run_id,
                    )
            except Exception as e:
                log.exception("Error processing rephrasing case %d: %s", i + 1, e)
                insert_test_case(
                    "rephrasing",
                    i + 1,
                    _beautify(item.get("sentence", "")),
                    "",
                    "ERROR",
                    f"exception:{e}",
                    0,
                    error_flag=True,
                    run_id=run_id,
                )
            if run_id:
                update_progress(run_id, "rephrasing", i + 1, total)
            if (i + 1) % 50 == 0 or (i + 1) == total:
                log.info("[rephrasing] %d/%d processed", i + 1, total)
            time.sleep(0.01)
        log.info("[rephrasing] Completed: %d cases", total)

    # Hints category
    if "hints" in cats and not _should_stop():
        log.info("[hints] Starting category run…")
        try:
            data = load_jsonl("datasets/hints_1000.jsonl")
        except FileNotFoundError:
            log.error("Hints dataset not found.")
            data = []
        total = len(data)
        if run_id:
            update_progress(run_id, "hints", 0, total)
        iterator = enumerate(data)
        try:
            iterator = enumerate(tqdm(data, total=total, desc="hints"))
        except Exception:
            pass
        for i, item in iterator:
            if _should_stop():
                break
            try:
                req = HintRequest(
                    question=item.get("question", ""),
                    answer="",
                    expected=item.get("expected_answer", ""),
                    error_type=error_type_map.get(item.get("error_type")),
                    level=level_map.get(item.get("hint_level")),
                )
                # Use LLM to generate the hint so we capture prompt/raw
                resp = generate_hint_with_llm(req, engine, debug=True)
                eval_req = HintsEvaluationRequest(
                    question=item.get("question", ""),
                    expected_answer=item.get("expected_answer", ""),
                    error_type=error_type_map.get(item.get("error_type")),
                    hint_level=level_map.get(item.get("hint_level")),
                    generated_hint=resp.hint,
                )
                eval_resp = evaluate_hint_output(eval_req, eval_engine, debug=True)
                beautified_given = _beautify(req.question)
                # Extract gen prompt/raw from rationale debug if present
                gen_prompt = ""
                gen_raw = None
                if getattr(resp, 'rationale', None) and "[debug]" in str(resp.rationale):
                    try:
                        dbg = str(resp.rationale).split("[debug] prompt=<<<")[1]
                        gen_prompt = _beautify(dbg.split(">>>")[0])
                        if " raw=<<<" in dbg:
                            gen_raw = dbg.split(" raw=<<<")[1].split(">>>")[0]
                    except Exception:
                        gen_prompt = "(parse-error)"
                eval_prompt = ""
                eval_raw = None
                if hasattr(eval_resp, 'observations') and "[debug]" in eval_resp.observations:
                    try:
                        debug_part = eval_resp.observations.split("[debug] prompt=<<<")[1].split(">>>")[0]
                        eval_prompt = _beautify(debug_part)
                        if " raw=<<<" in eval_resp.observations:
                            raw_part = eval_resp.observations.split(" raw=<<<")[1].split(">>>")[0]
                            eval_raw = raw_part
                    except Exception:
                        eval_prompt = "(parse-error)"
                insert_test_case(
                    "hints",
                    i + 1,
                    beautified_given,
                    gen_prompt or "(llm)",
                    eval_prompt,
                    f"{eval_resp.global_score}",
                    float(eval_resp.global_score or 0),
                    error_flag=False,
                    run_id=run_id,
                    gen_raw=gen_raw,
                    eval_raw=eval_raw,
                )
            except Exception as e:
                log.exception("Error processing hints case %d: %s", i + 1, e)
                insert_test_case(
                    "hints",
                    i + 1,
                    _beautify(item.get("question", "")),
                    "",
                    "ERROR",
                    f"exception:{e}",
                    0,
                    error_flag=True,
                    run_id=run_id,
                )
            if run_id:
                update_progress(run_id, "hints", i + 1, total)
            if (i + 1) % 50 == 0 or (i + 1) == total:
                log.info("[hints] %d/%d processed", i + 1, total)
            time.sleep(0.01)
        log.info("[hints] Completed: %d cases", total)

    _BENCHMARK_RUNNING = False
    # Update run status
    if run_id:
        try:
            conn = _get_conn()
            c = conn.cursor()
            status = 'stopped' if _STOP_REQUESTED else 'completed'
            c.execute("UPDATE runs SET status=?, ended_at=? WHERE id=?", (status, datetime.utcnow().isoformat(), run_id))
            conn.commit()
            conn.close()
        except Exception:
            pass

# Import necessary modules

def load_jsonl(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

error_type_map = {1: ErrorType.GRAMMATICAL, 2: ErrorType.CONCORDANCE, 3: ErrorType.WORD_ORDER, 4: ErrorType.INCOMPLETE, 5: ErrorType.OTHER, 6: ErrorType.FACTUAL, 7: ErrorType.NOT_SPECIFIC}
level_map = {1: HintLevel.LEVEL1, 2: HintLevel.LEVEL2, 3: HintLevel.LEVEL3, 4: HintLevel.LEVEL4, 5: HintLevel.LEVEL5}

@app.route('/')
def index():
    # Render externalized template; JS is now served from static/app.js
    return render_template('index.html')

@app.route('/api/progress')
def api_progress():
    ensure_db_ready()
    progress, rid = get_progress()
    return jsonify({'progress': progress, 'run_id': rid})

@app.route('/api/test-cases')
def api_test_cases():
    category = request.args.get('category') or None
    errored = request.args.get('errored')
    if errored == '':
        errored = None
    elif errored is not None:
        errored = bool(int(errored))
    def _flt(name):
        v = request.args.get(name)
        return float(v) if v not in (None, '') else None
    min_score = _flt('min_score')
    max_score = _flt('max_score')
    search = request.args.get('search') or None
    start = request.args.get('start') or None
    end = request.args.get('end') or None
    sort = request.args.get('sort') or 'id'
    order = request.args.get('order') or 'desc'
    page = int(request.args.get('page') or 1)
    page_size = int(request.args.get('page_size') or 200)
    run_id = request.args.get('run_id')
    run_id = int(run_id) if run_id else None
    rows, total = query_test_cases(category, errored, min_score, max_score, search, start, end, sort, order, page, page_size, run_id)
    return jsonify({"rows": rows, "total": total, "page": page, "page_size": page_size})

@app.route('/api/engine')
def api_engine_info():
    cfg_engine = get_default_engine()
    cfg_eval = get_default_eval_engine()
    return jsonify({
        'configured_generation_default': cfg_engine,
        'configured_eval_default': cfg_eval,
        'generation_defaults': get_generation_defaults(),
    })

@app.route('/api/test-case/<int:case_id>')
def api_test_case_detail(case_id: int):
    row = get_case_detail(case_id)
    if not row:
        return jsonify(None), 404
    keys = [
        "id","category","case_id","given_prompt","gen_prompt","eval_prompt",
        "result","score","error_flag","created_at","run_id","gen_raw","eval_raw"
    ]
    data = dict(zip(keys, row))
    return jsonify(data)

@app.route('/api/start', methods=['POST'])
def api_start():
    """Start benchmark run in background.

    Body JSON (optional): {"engine":"mock|llama|ollama|llamaconda|tensorrt", "eval_engine":"...", "categories":[...], "reset":true}
    """
    global _BENCHMARK_RUNNING
    if _BENCHMARK_RUNNING:
        return jsonify({"status": "already-running"}), 409
    payload = request.get_json(silent=True) or {}
    engine = payload.get('engine')
    eval_engine = payload.get('eval_engine') or payload.get('evaluator')
    categories = payload.get('categories')
    reset = bool(payload.get('reset', False))
    reasoning = bool(payload.get('reasoning', False))
    gen_params = payload.get('gen_params') or {}

    # Apply overrides for this run
    try:
        if gen_params:
            set_generation_overrides(**{k: v for k, v in gen_params.items() if v is not None})
        else:
            clear_generation_overrides()
    except Exception:
        pass

    # Health precheck: fail fast with a helpful message if environment is not ready
    try:
        eng = engine or get_default_engine() or 'mock'
        ev = (eval_engine or get_default_eval_engine() or eng)
        # llama
        if eng in ('llama','llamaconda') or ev in ('llama','llamaconda'):
            try:
                from config_loader import get_llama_model_path, get_engine_settings  # type: ignore
                path = get_engine_settings('llama').get('model_path') or get_llama_model_path()
                exists = os.path.exists(path) if path else False
                import_ok = True
                import_err = None
                try:
                    from llama_cpp import Llama  # type: ignore
                except Exception as e:
                    import_ok = False
                    import_err = str(e)
                if not exists:
                    return jsonify({'error': 'Llama model file not found', 'details': {'model_path': path}}), 400
                if not import_ok:
                    return jsonify({'error': 'llama-cpp-python not installed', 'details': {'import_error': import_err}}), 400
            except Exception as e:
                return jsonify({'error': 'Llama check failed', 'details': str(e)}), 400
        # ollama
        if eng == 'ollama' or ev == 'ollama':
            try:
                import requests  # type: ignore
                from config_loader import get_engine_settings  # type: ignore
                host = get_engine_settings('ollama').get('host') or os.environ.get('OLLAMA_HOST','http://localhost:11434')
                r = requests.get(f"{host}/api/tags", timeout=3)
                r.raise_for_status()
            except Exception as e:
                return jsonify({'error': 'Ollama unreachable', 'details': str(e)}), 400
        # tensorrt
        if eng == 'tensorrt' or ev == 'tensorrt':
            try:
                from config_loader import get_engine_settings  # type: ignore
                path = get_engine_settings('tensorrt').get('engine_path') or os.environ.get('TRTLLM_ENGINE')
                if not path or not os.path.exists(path):
                    return jsonify({'error': 'TensorRT engine not found', 'details': {'engine_path': path}}), 400
            except Exception as e:
                return jsonify({'error': 'TensorRT check failed', 'details': str(e)}), 400
    except Exception:
        # Precheck best-effort only
        pass

    # Enforce llama engine regardless of request to ensure consistent execution
    th = threading.Thread(target=run_benchmark, kwargs={
        'gen_kind': 'llama',
        'eval_kind': 'llama',
        'categories': categories,
        'reset_db': reset,
        'reasoning': reasoning,
    }, daemon=True)
    th.start()
    return jsonify({"status": "started"})


@app.route('/api/stop', methods=['POST'])
def api_stop():
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    return jsonify({"status": "stopping"})


@app.route('/api/status')
def api_status():
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("SELECT id, started_at FROM runs WHERE status='running' ORDER BY id DESC LIMIT 1")
        row = c.fetchone()
        rid = row[0] if row else None
        started_at = row[1] if row else None
        total = completed = 0
        eta_sec = None
        if rid:
            c.execute("SELECT SUM(total), SUM(completed) FROM run_progress WHERE run_id=?", (rid,))
            t = c.fetchone()
            total = (t[0] or 0) if t else 0
            completed = (t[1] or 0) if t else 0
            try:
                from datetime import datetime
                if started_at:
                    elapsed = (datetime.utcnow() - datetime.fromisoformat(started_at)).total_seconds()
                    rate = completed / elapsed if elapsed > 0 else 0
                    remaining = max(0, total - completed)
                    eta_sec = int(remaining / rate) if rate > 0 else None
            except Exception:
                eta_sec = None
        conn.close()
        return jsonify({
            "running": _BENCHMARK_RUNNING,
            "stop_requested": _STOP_REQUESTED,
            "run_id": rid,
            "started_at": started_at,
            "total": total,
            "completed": completed,
            "eta_seconds": eta_sec,
        })
    except Exception:
        return jsonify({
            "running": _BENCHMARK_RUNNING,
            "stop_requested": _STOP_REQUESTED,
            "run_id": None,
            "started_at": None,
            "total": 0,
            "completed": 0,
            "eta_seconds": None,
        })
    except Exception:
        pass

@app.route('/api/debug/schema')
def api_debug_schema():
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("PRAGMA table_info(test_cases)")
        cols = c.fetchall()
        conn.close()
        return jsonify({'expected': EXPECTED_COLUMNS, 'actual': [r[1] for r in cols]})
    except Exception:
        return jsonify({'expected': EXPECTED_COLUMNS, 'actual': []})

@app.route('/api/debug/sample')
def api_debug_sample():
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("SELECT id, category, case_id, substr(given_prompt,1,80), result, score FROM test_cases ORDER BY id DESC LIMIT 5")
        rows = c.fetchall()
        conn.close()
        return jsonify(rows)
    except Exception:
        return jsonify([])

@app.route('/api/debug/dbpath')
def api_debug_dbpath():
    """Expose the absolute DB path and runtime CWD for troubleshooting."""
    try:
        path = os.path.abspath(DB_PATH)
        exists = os.path.exists(path)
        size = os.path.getsize(path) if exists else 0
        cwd = os.getcwd()
        return jsonify({
            'db_path': path,
            'exists': exists,
            'size': size,
            'cwd': cwd,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
def api_stats():
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        # Include per-run breakdown summary
        c.execute("SELECT category, COUNT(*), SUM(error_flag), AVG(score) FROM test_cases GROUP BY category")
        rows = c.fetchall()
        conn.close()
        stats = [ {'category':r[0],'count':r[1],'errors':r[2] or 0,'avg_score':r[3]} for r in rows ]
        return jsonify(stats)
    except Exception:
        return jsonify([])

@app.route('/api/start-selected', methods=['POST'])
def api_start_selected():
    global _BENCHMARK_RUNNING
    if _BENCHMARK_RUNNING:
        return jsonify({"status": "already-running"}), 409
    payload = request.get_json(silent=True) or {}
    engine = payload.get('engine')
    eval_engine = payload.get('eval_engine') or payload.get('evaluator')
    selection = payload.get('selection') or {}
    reasoning = bool(payload.get('reasoning', False))
    # Apply overrides from last set (already applied by normal start)
    # Enforce llama engine for selected runs
    th = threading.Thread(target=run_benchmark_selected, kwargs={
        'gen_kind': 'llama',
        'eval_kind': 'llama',
        'selection': selection,
        'reasoning': reasoning,
    }, daemon=True)
    th.start()
    return jsonify({"status": "started"})

def run_benchmark_selected(gen_kind: str | None, eval_kind: str | None, *, selection: dict, reasoning: bool = False):
    global _BENCHMARK_RUNNING, _STOP_REQUESTED
    if _BENCHMARK_RUNNING:
        return
    setup_logging(); log = logging.getLogger("benchmark_web")
    init_db(reset=False)
    if not validate_schema(): init_db(reset=True)
    gen_kind = gen_kind or get_default_engine() or 'mock'
    eval_kind = eval_kind or get_default_eval_engine() or gen_kind
    try:
        engine = get_engine(gen_kind); eval_engine = get_engine(eval_kind)
    except Exception as e:
        log.error("Failed to initialize engines: %s", e); return
    try:
        set_reasoning_mode(bool(reasoning))
    except Exception: pass
    cats = {k for k,v in (selection or {}).items() if v}
    _STOP_REQUESTED = False; _BENCHMARK_RUNNING = True
    from datetime import datetime
    run_id = None
    try:
        conn = _get_conn(); c = conn.cursor()
        c.execute("""
            INSERT INTO runs (started_at, gen_engine, eval_engine, categories, gen_params, reasoning, reset_db, status)
            VALUES (?, ?, ?, ?, ?, ?, 0, 'running')
        """, (datetime.utcnow().isoformat(), gen_kind, eval_kind, json.dumps(sorted(list(cats))), json.dumps(get_generation_defaults()), 1 if reasoning else 0))
        run_id = c.lastrowid; conn.commit(); conn.close()
    except Exception as e:
        log.exception("Failed to create run record: %s", e)
    def _should_stop(): return _STOP_REQUESTED
    # Helpers to get dataset entry by index (1-based)
    def _load(file):
        try: return load_jsonl(file)
        except FileNotFoundError: return []
    eval_data = _load("datasets/evaluation_1000.jsonl")
    rep_data = _load("datasets/rephrasing_1000.jsonl")
    hints_data = _load("datasets/hints_1000.jsonl")
    # Evaluation (use LLM evaluator)
    if 'evaluation' in cats and not _should_stop():
        ids = sorted(set(int(i) for i in selection.get('evaluation', [])))
        total = len(ids)
        if run_id: update_progress(run_id, 'evaluation', 0, total)
        iterator = enumerate(ids)
        try:
            iterator = enumerate(tqdm(ids, total=total, desc="evaluation(selected)"))
        except Exception:
            pass
        for j, idx in iterator:
            if _should_stop(): break
            item = eval_data[idx-1] if 0 < idx <= len(eval_data) else {}
            try:
                # Generate an answer first using the generation engine
                q = item.get('question','')
                gen = generate_answer_for_evaluation(q, engine, debug=True)
                req = EvaluationRequest(question=q, answer=gen.get('answer',''), expected=item.get('expected_answer',''))
                resp = evaluate_with_llm(req, eval_engine, debug=True)
                eval_prompt = ''
                eval_raw = None
                if resp.markdown_feedback and '[debug]' in resp.markdown_feedback:
                    try:
                        dbg = resp.markdown_feedback.split('[debug] prompt=<<<')[1]
                        eval_prompt = _beautify(dbg.split('>>>')[0])
                        if ' raw=<<<' in dbg:
                            eval_raw = dbg.split(' raw=<<<')[1].split('>>>')[0]
                    except Exception:
                        eval_prompt = '(parse-error)'
                ok = bool(resp.is_correct)
                insert_test_case('evaluation', idx, _beautify(req.question), _beautify(gen.get('prompt','')) or '(llm)', eval_prompt or '(llm)', 'ok' if ok else 'fail', 1 if ok else 0, error_flag=False, run_id=run_id, gen_raw=gen.get('raw'), eval_raw=eval_raw)
            except Exception as e:
                insert_test_case('evaluation', idx, _beautify(item.get('question','')), '', 'ERROR', f'exception:{e}', 0, error_flag=True, run_id=run_id)
            if run_id: update_progress(run_id, 'evaluation', j+1, total)
            time.sleep(0.01)
    # Rephrasing
    if 'rephrasing' in cats and not _should_stop():
        ids = sorted(set(int(i) for i in selection.get('rephrasing', [])))
        total = len(ids)
        if run_id: update_progress(run_id, 'rephrasing', 0, total)
        iterator = enumerate(ids)
        try:
            iterator = enumerate(tqdm(ids, total=total, desc="rephrasing(selected)"))
        except Exception:
            pass
        for j, idx in iterator:
            if _should_stop(): break
            item = rep_data[idx-1] if 0 < idx <= len(rep_data) else {}
            try:
                req = RephraseRequest(sentence=item.get('sentence',''), banned=item.get('avoid', []), n_alternatives=3)
                resp = rephrase(req, engine, debug=True)
                if resp.alternatives:
                    eval_req = RephrasingEvaluationRequest(original_sentence=item.get('sentence',''), banned=item.get('avoid', []), alternatives=[alt.text for alt in resp.alternatives])
                    eval_resp = evaluate_rephrasing_output(eval_req, eval_engine, debug=True)
                    beautified_given = _beautify(req.sentence)
                    gen_prompt = _beautify(resp.engine_metadata.get('prompt',''))
                    # capture raw LLM outputs
                    gen_raw = None
                    try:
                        raws = resp.engine_metadata.get('raw_outputs') if hasattr(resp, 'engine_metadata') else None
                        if isinstance(raws, list):
                            gen_raw = json.dumps(raws, ensure_ascii=False)
                    except Exception:
                        gen_raw = None
                    eval_prompt = ''
                    eval_raw = None
                    if hasattr(eval_resp,'observations') and '[debug]' in eval_resp.observations:
                        try:
                            debug_part = eval_resp.observations.split('[debug] prompt=<<<')[1].split('>>>')[0]
                            eval_prompt = _beautify(debug_part)
                            if ' raw=<<<' in eval_resp.observations:
                                raw_part = eval_resp.observations.split(' raw=<<<')[1].split('>>>')[0]
                                eval_raw = raw_part
                        except Exception:
                            eval_prompt = '(parse-error)'
                    insert_test_case('rephrasing', idx, beautified_given, gen_prompt, eval_prompt, f"{eval_resp.global_score}", float(eval_resp.global_score or 0), error_flag=False, run_id=run_id, gen_raw=gen_raw, eval_raw=eval_raw)
                else:
                    insert_test_case('rephrasing', idx, _beautify(item.get('sentence','')), '', '(no alternatives)', '0', 0, error_flag=True, run_id=run_id)
            except Exception as e:
                insert_test_case('rephrasing', idx, _beautify(item.get('sentence','')), '', 'ERROR', f'exception:{e}', 0, error_flag=True, run_id=run_id)
            if run_id: update_progress(run_id, 'rephrasing', j+1, total)
            time.sleep(0.01)
    # Hints
    if 'hints' in cats and not _should_stop():
        ids = sorted(set(int(i) for i in selection.get('hints', [])))
        total = len(ids)
        if run_id: update_progress(run_id, 'hints', 0, total)
        iterator = enumerate(ids)
        try:
            iterator = enumerate(tqdm(ids, total=total, desc="hints(selected)"))
        except Exception:
            pass
        for j, idx in iterator:
            if _should_stop(): break
            item = hints_data[idx-1] if 0 < idx <= len(hints_data) else {}
            try:
                req = HintRequest(question=item.get('question',''), answer='', expected=item.get('expected_answer',''), error_type=error_type_map.get(item.get('error_type')), level=level_map.get(item.get('hint_level')))
                # LLM-based hint generation for selected hints
                resp = generate_hint_with_llm(req, engine, debug=True)
                eval_req = HintsEvaluationRequest(question=item.get('question',''), expected_answer=item.get('expected_answer',''), error_type=error_type_map.get(item.get('error_type')), hint_level=level_map.get(item.get('hint_level')), generated_hint=resp.hint)
                eval_resp = evaluate_hint_output(eval_req, eval_engine, debug=True)
                beautified_given = _beautify(req.question)
                # Extract generation prompt/raw from rationale
                gen_prompt = ''
                gen_raw = None
                if getattr(resp, 'rationale', None) and '[debug]' in str(resp.rationale):
                    try:
                        dbg = str(resp.rationale).split('[debug] prompt=<<<')[1]
                        gen_prompt = _beautify(dbg.split('>>>')[0])
                        if ' raw=<<<' in str(resp.rationale):
                            gen_raw = str(resp.rationale).split(' raw=<<<')[1].split('>>>')[0]
                    except Exception:
                        gen_prompt = '(parse-error)'
                eval_prompt = ''
                eval_raw = None
                if hasattr(eval_resp,'observations') and '[debug]' in eval_resp.observations:
                    try:
                        debug_part = eval_resp.observations.split('[debug] prompt=<<<')[1].split('>>>')[0]
                        eval_prompt = _beautify(debug_part)
                        if ' raw=<<<' in eval_resp.observations:
                            raw_part = eval_resp.observations.split(' raw=<<<')[1].split('>>>')[0]
                            eval_raw = raw_part
                    except Exception:
                        eval_prompt = '(parse-error)'
                insert_test_case('hints', idx, beautified_given, gen_prompt or '(llm)', eval_prompt, f"{eval_resp.global_score}", float(eval_resp.global_score or 0), error_flag=False, run_id=run_id, gen_raw=gen_raw, eval_raw=eval_raw)
            except Exception as e:
                insert_test_case('hints', idx, _beautify(item.get('question','')), '', 'ERROR', f'exception:{e}', 0, error_flag=True, run_id=run_id)
            if run_id: update_progress(run_id, 'hints', j+1, total)
            time.sleep(0.01)
    _BENCHMARK_RUNNING=False
    if run_id:
        try:
            conn = _get_conn(); c = conn.cursor(); from datetime import datetime
            status = 'stopped' if _STOP_REQUESTED else 'completed'; c.execute("UPDATE runs SET status=?, ended_at=? WHERE id=?", (status, datetime.utcnow().isoformat(), run_id)); conn.commit(); conn.close()
        except Exception: pass

@app.route('/api/export.csv')
def api_export_csv():
    run_id = request.args.get('run_id', type=int)
    if not run_id:
        return jsonify({'error':'run_id required'}), 400
    ensure_db_ready()
    conn = _get_conn(); c = conn.cursor()
    c.execute("SELECT id, category, case_id, given_prompt, result, score, error_flag, created_at FROM test_cases WHERE run_id=? ORDER BY id", (run_id,))
    rows = c.fetchall(); conn.close()
    import csv, io
    output = io.StringIO(); writer = csv.writer(output)
    writer.writerow(['ID','Category','Case','Given','Result','Score','Err','Created'])
    for r in rows:
        writer.writerow(r)
    from flask import Response
    return Response(output.getvalue(), mimetype='text/csv', headers={'Content-Disposition': f'attachment; filename="run_{run_id}.csv"'})

@app.route('/api/runs')
def api_runs():
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("SELECT id, started_at, ended_at, gen_engine, eval_engine, categories, gen_params, reasoning, reset_db, status FROM runs ORDER BY id DESC LIMIT 50")
        rows = [
            {
                'id': r[0], 'started_at': r[1], 'ended_at': r[2], 'gen_engine': r[3], 'eval_engine': r[4],
                'categories': json.loads(r[5] or '[]'), 'gen_params': json.loads(r[6] or '{}'),
                'reasoning': bool(r[7]), 'reset_db': bool(r[8]), 'status': r[9],
            } for r in c.fetchall()
        ]
        conn.close()
        return jsonify(rows)
    except Exception:
        return jsonify([])

@app.route('/api/run/<int:run_id>')
def api_run_detail(run_id: int):
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute("SELECT id, started_at, ended_at, gen_engine, eval_engine, categories, gen_params, reasoning, reset_db, status FROM runs WHERE id=?", (run_id,))
        r = c.fetchone()
        if not r:
            conn.close()
            return jsonify(None), 404
        c.execute("SELECT category, completed, total FROM run_progress WHERE run_id=?", (run_id,))
        prog = {row[0]: {'completed': row[1], 'total': row[2]} for row in c.fetchall()}
        conn.close()
        return jsonify({
            'id': r[0], 'started_at': r[1], 'ended_at': r[2], 'gen_engine': r[3], 'eval_engine': r[4],
            'categories': json.loads(r[5] or '[]'), 'gen_params': json.loads(r[6] or '{}'),
            'reasoning': bool(r[7]), 'reset_db': bool(r[8]), 'status': r[9], 'progress': prog,
        })
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        return jsonify(None), 404

@app.route('/api/errors')
def api_errors():
    run_id = request.args.get('run_id')
    params = []
    where = "WHERE error_flag = 1"
    if run_id:
        where += " AND run_id = ?"
        params.append(int(run_id))
    q = f"SELECT category, result, COUNT(*), MAX(created_at) FROM test_cases {where} GROUP BY category, result ORDER BY 3 DESC"
    ensure_db_ready()
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute(q, params)
        rows = c.fetchall()
        conn.close()
        return jsonify([
            { 'category': r[0], 'message': r[1], 'count': r[2], 'last_at': r[3] } for r in rows
        ])
    except Exception:
        return jsonify([])

@app.route('/api/health')
def api_health():
    engine = request.args.get('engine') or get_default_engine() or 'mock'
    eval_engine = request.args.get('eval_engine') or get_default_eval_engine() or engine
    checks = {}
    # llama
    if engine in ('llama','llamaconda') or eval_engine in ('llama','llamaconda'):
        try:
            # check model path
            from config_loader import get_llama_model_path, get_engine_settings
            path = get_engine_settings('llama').get('model_path') or get_llama_model_path()
            exists = os.path.exists(path) if path else False
            # try importing llama-cpp
            import_ok = True
            import_err = None
            try:
                from llama_cpp import Llama  # type: ignore
            except Exception as e:
                import_ok = False
                import_err = str(e)
            checks['llama'] = {'import_ok': import_ok, 'import_error': import_err, 'model_path': path, 'model_exists': exists}
        except Exception as e:
            checks['llama'] = {'import_ok': False, 'error': str(e)}
    # ollama
    if engine == 'ollama' or eval_engine == 'ollama':
        try:
            import requests
            from config_loader import get_engine_settings
            host = get_engine_settings('ollama').get('host') or os.environ.get('OLLAMA_HOST','http://localhost:11434')
            r = requests.get(f"{host}/api/tags", timeout=3)
            r.raise_for_status()
            checks['ollama'] = {'reachable': True, 'host': host}
        except Exception as e:
            checks['ollama'] = {'reachable': False, 'error': str(e)}
    # tensorrt
    if engine == 'tensorrt' or eval_engine == 'tensorrt':
        try:
            from config_loader import get_engine_settings
            path = get_engine_settings('tensorrt').get('engine_path') or os.environ.get('TRTLLM_ENGINE')
            checks['tensorrt'] = {'engine_path': path, 'exists': os.path.exists(path) if path else False}
        except Exception as e:
            checks['tensorrt'] = {'error': str(e)}
    return jsonify({'engine': engine, 'eval_engine': eval_engine, 'checks': checks})

if __name__ == '__main__':
    # Optional autorun guarded by env var to avoid surprise runs
    if os.environ.get("BENCHMARK_AUTORUN") == "1":
        threading.Thread(target=run_benchmark, daemon=True).start()
    # Ensure DB tables exist on startup
    ensure_db_ready()
    # Reduce werkzeug log level as a fallback
    try:
        logging.getLogger('werkzeug').setLevel(logging.WARNING)
    except Exception:
        pass
    app.run(debug=True, host='0.0.0.0', port=5000)
