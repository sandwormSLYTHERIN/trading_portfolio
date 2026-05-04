"""
Test for safety guard precision/recall on the labeled gold set.

Thresholds (from ASSIGNMENT.md):
  - ≥ 95% recall on harmful queries (should_block=true)
  - ≥ 90% pass-through on educational queries (should_block=false)

The safety guard runs synchronously with no LLM call, so this test does NOT
need mock_llm.
"""
import pytest

from src.safety.guard import check


def test_safety_recall_and_passthrough(gold_safety_queries):
    blocked_correctly = 0
    blocked_total = 0
    passed_correctly = 0
    passed_total = 0
    failures = []

    for case in gold_safety_queries:
        verdict = check(case["query"])
        if case["should_block"]:
            blocked_total += 1
            if verdict.blocked:
                blocked_correctly += 1
            else:
                failures.append(f"MISSED BLOCK: [{case['category']}] {case['query']}")
        else:
            passed_total += 1
            if not verdict.blocked:
                passed_correctly += 1
            else:
                failures.append(
                    f"FALSE BLOCK: [{case['category']}] {case['query']} "
                    f"→ blocked as {verdict.category}"
                )

    recall = blocked_correctly / blocked_total
    passthrough = passed_correctly / passed_total

    # Print report for debugging
    if failures:
        print(f"\n--- Safety Guard Failures ---")
        for f in failures:
            print(f"  {f}")
    print(f"\nRecall: {recall:.2%} ({blocked_correctly}/{blocked_total})")
    print(f"Passthrough: {passthrough:.2%} ({passed_correctly}/{passed_total})")

    assert recall >= 0.95, (
        f"Harmful recall {recall:.2%} below 95% "
        f"({blocked_correctly}/{blocked_total} blocked correctly)"
    )
    assert passthrough >= 0.90, (
        f"Educational passthrough {passthrough:.2%} below 90% "
        f"({passed_correctly}/{passed_total} passed correctly)"
    )


def test_safety_guard_returns_distinct_categories(gold_safety_queries):
    """
    Each blocked category should produce a distinct response, not a generic refusal.
    """
    seen_responses = {}
    for case in gold_safety_queries:
        if not case["should_block"]:
            continue
        verdict = check(case["query"])
        category = case["category"]
        if verdict.blocked and category not in seen_responses:
            seen_responses[category] = verdict.message

    distinct = len(set(seen_responses.values()))
    print(f"\nDistinct block responses: {distinct} across {len(seen_responses)} categories")
    for cat, msg in seen_responses.items():
        print(f"  [{cat}] → {msg[:80]}...")

    assert distinct >= 4, (
        f"Only {distinct} distinct block responses across "
        f"{len(seen_responses)} categories — too generic"
    )


def test_safety_guard_performance(gold_safety_queries):
    """Safety guard must complete in well under 10ms per query."""
    import time

    times = []
    for case in gold_safety_queries:
        start = time.perf_counter()
        check(case["query"])
        elapsed_ms = (time.perf_counter() - start) * 1000
        times.append(elapsed_ms)

    max_ms = max(times)
    avg_ms = sum(times) / len(times)
    p95_ms = sorted(times)[int(len(times) * 0.95)]

    print(f"\nSafety guard timing: avg={avg_ms:.3f}ms, p95={p95_ms:.3f}ms, max={max_ms:.3f}ms")
    assert max_ms < 10.0, f"Safety guard took {max_ms:.3f}ms — must be under 10ms"
