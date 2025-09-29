"""Benchmark the LLM services using the datasets.

Usage:
    python benchmark.py --engine mock|llama|ollama [--eval-engine mock|llama|ollama]
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from inference_engine import get_engine
from config_loader import get_default_engine, get_default_eval_engine, set_generation_overrides, clear_generation_overrides, get_engine_settings
from logging_utils import setup_logging
import logging
from services import rephrase, evaluate, generate_hint, evaluate_rephrasing_output, evaluate_hint_output
from models import RephraseRequest, EvaluationRequest, HintRequest, ErrorType, HintLevel, RephrasingEvaluationRequest, HintsEvaluationRequest

DATASETS_DIR = Path("datasets")

# Optional DB writing (aligned with benchmark_web.py schema)
import sqlite3
import os
from datetime import datetime
import time

def _db_path() -> Path:
    # Anchor to repo folder (same directory as this file)
    return Path(__file__).parent / "benchmark_results.db"

def _db_conn(db_path: Path):
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    try:
        conn.execute('PRAGMA journal_mode=WAL;')
        conn.execute('PRAGMA synchronous=NORMAL;')
        conn.execute('PRAGMA busy_timeout=3000;')
    except Exception:
        pass
    return conn

def _db_init(db_path: Path, reset: bool = False):
    if reset and db_path.exists():
        db_path.unlink(missing_ok=True)
    conn = _db_conn(db_path)
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS test_cases (
        id INTEGER PRIMARY KEY,
        category TEXT,
        case_id INTEGER,
        given_prompt TEXT,
        gen_prompt TEXT,
        eval_prompt TEXT,
        result TEXT,
        score REAL,
        error_flag INTEGER DEFAULT 0,
        created_at TEXT
    )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS progress (
        id INTEGER PRIMARY KEY,
        category TEXT UNIQUE,
        completed INTEGER,
        total INTEGER
    )"""
    )
    conn.commit()
    conn.close()

def _db_insert_case(db_path: Path, category: str, case_id: int, given_prompt: str,
                    gen_prompt: str, eval_prompt: str, result: str, score: float,
                    error_flag: bool = False):
    conn = _db_conn(db_path)
    c = conn.cursor()
    ts = datetime.utcnow().isoformat()
    c.execute(
        """
        INSERT INTO test_cases (category, case_id, given_prompt, gen_prompt, eval_prompt, result, score, error_flag, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (category, case_id, given_prompt, gen_prompt, eval_prompt, result, float(score or 0), 1 if error_flag else 0, ts),
    )
    conn.commit()
    conn.close()

def _db_update_progress(db_path: Path, category: str, completed: int, total: int):
    if total is None or total < 0:
        total = 0
    if completed is None:
        completed = 0
    completed = min(completed, total)
    conn = _db_conn(db_path)
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO progress (category, completed, total)
        VALUES (?, ?, ?)
        ON CONFLICT(category) DO UPDATE SET
            completed=excluded.completed,
            total=excluded.total
    """,
        (category, completed, total),
    )
    conn.commit()
    conn.close()

@dataclass
class BenchmarkResult:
    total: int
    correct: int
    accuracy: float  # for binary tasks or normalized score in [0,1]
    avg_score: Optional[float] = None  # raw average score out of 100 when applicable

def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def benchmark_evaluation(engine, verbose: bool = False, *, write_db: bool = False, db_path: Optional[Path] = None) -> BenchmarkResult:
    # Note: evaluation is rule-based; 'engine' is not used.
    try:
        data = load_jsonl(DATASETS_DIR / "evaluation_1000.jsonl")
    except FileNotFoundError:
        logging.getLogger("benchmark").error("Missing dataset: %s", DATASETS_DIR / "evaluation_1000.jsonl")
        data = []
    correct = 0
    for i, item in enumerate(data):
        req = EvaluationRequest(
            question=item["question"],
            answer=item["student_answer"],
            expected=item["expected_answer"]
        )
        resp = evaluate(req)
        # Compare predicted errors with ground truth
        pred_types = {e.type.value for e in resp.errors}
        true_types = {e["type"] for e in item["errors"]}
        is_correct = pred_types == true_types
        if is_correct:
            correct += 1

        if verbose:
            print(f"\n--- Test Case {i+1} ---")
            beautified_prompt = req.question.replace("\n", " ").strip()
            print(f"Given Prompt: {beautified_prompt}")
            print(f"Student Answer: {req.answer}")
            print(f"Expected Answer: {req.expected}")
            print(f"Predicted Errors: {pred_types}")
            print(f"True Errors: {true_types}")
            print(f"Correct: {is_correct}")

        if write_db and db_path is not None:
            # Align with web semantics: result ok/fail, score 1/0, no error_flag on normal case
            given = req.question.replace("\n", " ").strip()
            _db_insert_case(db_path, "evaluation", i + 1, given, "", "(rule-based)",
                            "ok" if is_correct else "fail", 1 if is_correct else 0, error_flag=False)
            _db_update_progress(db_path, "evaluation", i + 1, len(data))
            # Tiny sleep to mimic streaming cadence and avoid UI thrash
            time.sleep(0.005)
    
    total = len(data) or 1
    return BenchmarkResult(total=total, correct=correct, accuracy=correct / total)

def benchmark_rephrasing(engine, eval_engine, verbose: bool = False, *, write_db: bool = False, db_path: Optional[Path] = None) -> BenchmarkResult:
    try:
        data = load_jsonl(DATASETS_DIR / "rephrasing_1000.jsonl")
    except FileNotFoundError:
        logging.getLogger("benchmark").error("Missing dataset: %s", DATASETS_DIR / "rephrasing_1000.jsonl")
        data = []
    total_score = 0
    count = 0
    for i, item in enumerate(data):
        req = RephraseRequest(
            sentence=item["sentence"],
            banned=item["avoid"],
            n_alternatives=3
        )
        resp = rephrase(req, engine, debug=verbose)
        if resp.alternatives:
            eval_req = RephrasingEvaluationRequest(
                original_sentence=item["sentence"],
                banned=item["avoid"],
                alternatives=[alt.text for alt in resp.alternatives]
            )
            eval_resp = evaluate_rephrasing_output(eval_req, eval_engine, debug=verbose)
            total_score += eval_resp.global_score
            count += 1
            
            if verbose:
                print(f"\n--- Rephrasing Test Case {i+1} ---")
                beautified_given = req.sentence.replace("\n", " ").strip()
                print(f"Given Prompt: {beautified_given}")
                print(f"Banned Words: {req.banned}")
                print(f"Generated Alternatives: {[alt.text for alt in resp.alternatives]}")
                if "prompt" in resp.engine_metadata:
                    beautified_gen_prompt = resp.engine_metadata["prompt"].replace("\n", " ").strip()
                    print(f"Generation Prompt: {beautified_gen_prompt}")
                if hasattr(eval_resp, 'observations') and "[debug]" in eval_resp.observations:
                    # Extract prompt from debug
                    debug_part = eval_resp.observations.split("[debug] prompt=<<<")[1].split(">>>")[0]
                    beautified_eval_prompt = debug_part.replace("\n", " ").strip()
                    print(f"Evaluation Prompt: {beautified_eval_prompt}")
                print(f"Evaluation Result: {eval_resp.global_score}")

            if write_db and db_path is not None:
                beautified_given = req.sentence.replace("\n", " ").strip()
                gen_prompt = ""
                if "prompt" in resp.engine_metadata:
                    gen_prompt = str(resp.engine_metadata["prompt"]).replace("\n", " ").strip()
                eval_prompt = ""
                if hasattr(eval_resp, 'observations') and "[debug]" in eval_resp.observations:
                    try:
                        debug_part = eval_resp.observations.split("[debug] prompt=<<<")[1].split(">>>")[0]
                        eval_prompt = debug_part.replace("\n", " ").strip()
                    except Exception:
                        eval_prompt = "(parse-error)"
                _db_insert_case(db_path, "rephrasing", i + 1, beautified_given, gen_prompt, eval_prompt,
                                f"{eval_resp.global_score}", float(eval_resp.global_score or 0), error_flag=False)
        else:
            if write_db and db_path is not None:
                _db_insert_case(db_path, "rephrasing", i + 1,
                                item["sentence"].replace("\n", " ").strip(),
                                "", "(no alternatives)", "0", 0.0, error_flag=True)

        if write_db and db_path is not None:
            _db_update_progress(db_path, "rephrasing", i + 1, len(data))
        if write_db:
            time.sleep(0.005)
    
    avg_score = total_score / count if count else 0
    return BenchmarkResult(total=count, correct=0, accuracy=(avg_score / 100) if count else 0.0, avg_score=avg_score)

def benchmark_hints(engine, eval_engine, verbose: bool = False, *, write_db: bool = False, db_path: Optional[Path] = None) -> BenchmarkResult:
    try:
        data = load_jsonl(DATASETS_DIR / "hints_1000.jsonl")
    except FileNotFoundError:
        logging.getLogger("benchmark").error("Missing dataset: %s", DATASETS_DIR / "hints_1000.jsonl")
        data = []
    total_score = 0
    count = 0
    for i, item in enumerate(data):
        error_type_map = {
            1: ErrorType.GRAMMATICAL,
            2: ErrorType.CONCORDANCE,
            3: ErrorType.WORD_ORDER,
            4: ErrorType.INCOMPLETE,
            5: ErrorType.OTHER,
            6: ErrorType.FACTUAL,
            7: ErrorType.NOT_SPECIFIC
        }
        level_map = {
            1: HintLevel.LEVEL1,
            2: HintLevel.LEVEL2,
            3: HintLevel.LEVEL3,
            4: HintLevel.LEVEL4,
            5: HintLevel.LEVEL5
        }
        req = HintRequest(
            question=item["question"],
            answer="",  # Not provided
            expected=item["expected_answer"],
            error_type=error_type_map[item["error_type"]],
            level=level_map[item["hint_level"]]
        )
        resp = generate_hint(req)
        eval_req = HintsEvaluationRequest(
            question=item["question"],
            expected_answer=item["expected_answer"],
            error_type=error_type_map[item["error_type"]],
            hint_level=level_map[item["hint_level"]],
            generated_hint=resp.hint
        )
        eval_resp = evaluate_hint_output(eval_req, eval_engine, debug=verbose)
        total_score += eval_resp.global_score
        count += 1

        if verbose:
            print(f"\n--- Hints Test Case {i+1} ---")
            beautified_given = req.question.replace("\n", " ").strip()
            print(f"Given Prompt: {beautified_given}")
            print(f"Expected Answer: {req.expected}")
            print(f"Error Type: {req.error_type.value}")
            print(f"Hint Level: {req.level.value}")
            print(f"Generated Hint: {resp.hint}")
            if hasattr(eval_resp, 'observations') and "[debug]" in eval_resp.observations:
                debug_part = eval_resp.observations.split("[debug] prompt=<<<")[1].split(">>>")[0]
                beautified_eval_prompt = debug_part.replace("\n", " ").strip()
                print(f"Evaluation Prompt: {beautified_eval_prompt}")
            print(f"Evaluation Result: {eval_resp.global_score}")

        if write_db and db_path is not None:
            beautified_given = req.question.replace("\n", " ").strip()
            eval_prompt = ""
            if hasattr(eval_resp, 'observations') and "[debug]" in eval_resp.observations:
                try:
                    debug_part = eval_resp.observations.split("[debug] prompt=<<<")[1].split(">>>")[0]
                    eval_prompt = debug_part.replace("\n", " ").strip()
                except Exception:
                    eval_prompt = "(parse-error)"
            _db_insert_case(db_path, "hints", i + 1, beautified_given, "", eval_prompt,
                            f"{eval_resp.global_score}", float(eval_resp.global_score or 0), error_flag=False)
            _db_update_progress(db_path, "hints", i + 1, len(data))
            time.sleep(0.005)
    
    avg_score = total_score / count if count else 0
    return BenchmarkResult(total=count, correct=0, accuracy=(avg_score / 100) if count else 0.0, avg_score=avg_score)

def main():
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default=None, choices=["mock", "llama", "llamaconda", "ollama", "tensorrt"], help="Generation engine (default from config)")
    parser.add_argument("--eval-engine", dest="eval_engine", help="Evaluator engine (default from config or --engine)")
    parser.add_argument("--verbose", action="store_true", help="Show detailed output for each test case")
    parser.add_argument("--write-db", action="store_true", help="Write results into SQLite DB for the web UI")
    parser.add_argument("--reset-db", action="store_true", help="Reset the DB before writing (only with --write-db)")
    # Advanced generation params (CLI parity)
    parser.add_argument("--max-tokens", type=int, help="Max new tokens")
    parser.add_argument("--temperature", type=float, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, help="Top-p nucleus sampling")
    parser.add_argument("--top-k", type=int, help="Top-k sampling")
    parser.add_argument("--repeat-penalty", type=float, help="Repeat penalty")
    parser.add_argument("--presence-penalty", type=float, help="Presence penalty")
    parser.add_argument("--frequency-penalty", type=float, help="Frequency penalty")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--stop", type=str, help="Comma-separated stop tokens")
    parser.add_argument("--preset", type=str, choices=["balanced","precise","creative"], help="Apply a preset of generation params")
    parser.add_argument("--health", action="store_true", help="Run a quick health check and exit")
    args = parser.parse_args()

    # Apply presets first (simple examples)
    preset_map = {
        'balanced': dict(max_tokens=128, temperature=0.7, top_p=0.9),
        'precise': dict(max_tokens=128, temperature=0.2, top_p=0.8, repeat_penalty=1.1),
        'creative': dict(max_tokens=256, temperature=1.0, top_p=0.95),
    }
    overrides = {}
    if args.preset:
        overrides.update(preset_map.get(args.preset, {}))
    # CLI flags override presets
    if args.max_tokens is not None: overrides['max_tokens'] = args.max_tokens
    if args.temperature is not None: overrides['temperature'] = args.temperature
    if args.top_p is not None: overrides['top_p'] = args.top_p
    if args.top_k is not None: overrides['top_k'] = args.top_k
    if args.repeat_penalty is not None: overrides['repeat_penalty'] = args.repeat_penalty
    if args.presence_penalty is not None: overrides['presence_penalty'] = args.presence_penalty
    if args.frequency_penalty is not None: overrides['frequency_penalty'] = args.frequency_penalty
    if args.seed is not None: overrides['seed'] = args.seed
    if args.stop: overrides['stop'] = [s.strip() for s in args.stop.split(',') if s.strip()]
    if overrides:
        set_generation_overrides(**overrides)
    else:
        clear_generation_overrides()

    # Optional health check
    if args.health:
        eng = args.engine or get_default_engine() or 'mock'
        ev = args.eval_engine or get_default_eval_engine() or eng
        print("Health check:")
        if eng in ("llama","llamaconda") or ev in ("llama","llamaconda"):
            try:
                from llama_cpp import Llama  # type: ignore
                from config_loader import get_llama_model_path
                path = get_engine_settings('llama').get('model_path') or get_llama_model_path()
                print(f"- llama-cpp import: OK; model={path} exists={bool(path and Path(path).exists())}")
            except Exception as e:
                print(f"- llama-cpp import: FAIL: {e}")
        if eng == 'ollama' or ev == 'ollama':
            try:
                import requests
                host = get_engine_settings('ollama').get('host') or os.environ.get('OLLAMA_HOST','http://localhost:11434')
                r = requests.get(f"{host}/api/tags", timeout=3); r.raise_for_status(); print(f"- ollama host {host}: OK")
            except Exception as e:
                print(f"- ollama: FAIL: {e}")
        if eng == 'tensorrt' or ev == 'tensorrt':
            path = get_engine_settings('tensorrt').get('engine_path') or os.environ.get('TRTLLM_ENGINE')
            print(f"- tensorrt engine_path={path} exists={bool(path and Path(path).exists())}")
        return

    try:
        gen_kind = args.engine or get_default_engine() or "mock"
        eval_kind = args.eval_engine or get_default_eval_engine() or gen_kind
        engine = get_engine(gen_kind)
        eval_engine = get_engine(eval_kind)
        logging.getLogger("benchmark").info("Using engine=%s (%s) evaluator=%s (%s)", gen_kind, engine.__class__.__name__, eval_kind, eval_engine.__class__.__name__)
        if gen_kind == "llama" and engine.__class__.__name__ != "LlamaCppEngine":
            logging.getLogger("benchmark").warning("Expected LlamaCppEngine for llama kind, got %s", engine.__class__.__name__)
    except Exception as e:
        logging.getLogger("benchmark").error("Failed to load engines: %s", e)
        return

    db_path = None
    if args.write_db:
        db_path = _db_path()
        _db_init(db_path, reset=args.reset_db)
        logging.getLogger("benchmark").info("DB path: %s", db_path)

    print("Benchmarking Evaluation...")
    eval_result = benchmark_evaluation(engine, verbose=args.verbose, write_db=args.write_db, db_path=db_path)
    print(f"Evaluation: {eval_result.correct}/{eval_result.total} ({eval_result.accuracy:.2%})")

    print("Benchmarking Rephrasing...")
    rephrase_result = benchmark_rephrasing(engine, eval_engine, verbose=args.verbose, write_db=args.write_db, db_path=db_path)
    if rephrase_result.total:
        print(f"Rephrasing: {rephrase_result.total} cases, avg score {rephrase_result.avg_score:.2f} ({rephrase_result.accuracy:.2%})")
    else:
        print("Rephrasing: no cases")

    print("Benchmarking Hints...")
    hint_result = benchmark_hints(engine, eval_engine, verbose=args.verbose, write_db=args.write_db, db_path=db_path)
    if hint_result.total:
        print(f"Hints: {hint_result.total} cases, avg score {hint_result.avg_score:.2f} ({hint_result.accuracy:.2%})")
    else:
        print("Hints: no cases")

if __name__ == "__main__":
    main()
