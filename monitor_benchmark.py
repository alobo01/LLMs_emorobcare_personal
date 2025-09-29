#!/usr/bin/env python3
"""
Monitor the benchmark CLI progress
"""
import time
import sqlite3
import os
from datetime import datetime

def check_progress():
    db_path = "benchmark_results.db"
    if not os.path.exists(db_path):
        print("🔍 Database not found - benchmark may not have started yet")
        return
    
    try:
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        
        # Check total test cases
        c.execute("SELECT COUNT(*) FROM test_cases")
        total = c.fetchone()[0]
        
        # Check by category
        c.execute("SELECT category, COUNT(*), SUM(CASE WHEN error_flag = 0 THEN 1 ELSE 0 END), AVG(score) FROM test_cases GROUP BY category")
        categories = c.fetchall()
        
        # Recent activity
        c.execute("SELECT category, case_id, result, score, created_at FROM test_cases ORDER BY id DESC LIMIT 5")
        recent = c.fetchall()
        
        conn.close()
        
        print(f"\n🚀 Benchmark Progress Report - {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 60)
        print(f"📊 Total test cases: {total}")
        
        if categories:
            print("\n📋 Progress by Category:")
            for cat, count, success, avg_score in categories:
                success_rate = (success / count * 100) if count > 0 else 0
                avg_score = avg_score or 0
                print(f"  🔹 {cat:12} | {count:4} cases | {success_rate:5.1f}% success | Avg: {avg_score:.2f}")
        
        if recent:
            print("\n🕒 Recent Activity:")
            for cat, case_id, result, score, created_at in recent:
                score_str = f"{score:.2f}" if score is not None else "N/A"
                print(f"  • {cat:12} #{case_id:3} | {result:10} | Score: {score_str}")
        
        print("\n" + "=" * 60)
        
    except Exception as e:
        print(f"❌ Error checking progress: {e}")

if __name__ == "__main__":
    while True:
        try:
            check_progress()
            time.sleep(10)  # Check every 10 seconds
        except KeyboardInterrupt:
            print("\n👋 Monitoring stopped")
            break
