"""
End-to-end quickstart: circuit breaker + token tracker + metrics, no LLM required.

Run:  python examples/quickstart.py
"""

from __future__ import annotations

import random
import time

from ralph_orchestrator import (
    get_agent_metrics,
    get_circuit_breaker_registry,
    get_memory_manager,
    get_token_tracker,
)


def fake_agent_call(agent_id: str, fail_rate: float = 0.2) -> dict:
    """Simulates an LLM-backed agent call."""
    time.sleep(random.uniform(0.05, 0.2))
    if random.random() < fail_rate:
        raise RuntimeError(f"{agent_id} transient failure")
    return {
        "input_tokens": random.randint(500, 2000),
        "output_tokens": random.randint(200, 800),
    }


def run_one(agent_id: str) -> None:
    registry = get_circuit_breaker_registry()
    tracker = get_token_tracker()
    metrics = get_agent_metrics()
    breaker = registry.get_breaker(agent_id)

    if not breaker.is_available():
        print(f"  [{agent_id}] circuit OPEN — skipping")
        return

    started = time.time()
    try:
        usage = fake_agent_call(agent_id)
        breaker.record_success()
        duration_ms = (time.time() - started) * 1000
        tracker.record_usage(
            agent_id=agent_id,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            model="claude-3-5-sonnet-20241022",
        )
        metrics.record_call(
            agent_id=agent_id,
            success=True,
            duration_ms=duration_ms,
            tokens=usage["input_tokens"] + usage["output_tokens"],
        )
        print(f"  [{agent_id}] OK  {duration_ms:.0f}ms  tokens={usage['input_tokens'] + usage['output_tokens']}")
    except Exception as exc:
        breaker.record_failure()
        duration_ms = (time.time() - started) * 1000
        metrics.record_call(
            agent_id=agent_id,
            success=False,
            duration_ms=duration_ms,
            error_type=type(exc).__name__,
        )
        print(f"  [{agent_id}] FAIL  {exc}")


def main() -> None:
    random.seed(42)
    agents = ["pricing_agent", "inventory_agent", "research_agent"]

    print("Running 30 simulated agent calls...")
    for i in range(30):
        run_one(random.choice(agents))

    print("\n--- Health summary ---")
    health = get_agent_metrics().get_all_health(period="all")
    for agent_id, row in health.items():
        print(
            f"  {agent_id:18}  health={row['health_score']:3d}  "
            f"status={row['status']:10}  success={row['success_rate']:.1f}%"
        )

    print("\n--- Cost summary (all time) ---")
    stats = get_token_tracker().get_all_stats(period="all")
    total = sum(row["total_cost_usd"] for row in stats.values())
    for agent_id, row in stats.items():
        print(
            f"  {agent_id:18}  calls={row['total_calls']:3d}  "
            f"tokens={row['total_tokens']:>6}  cost=${row['total_cost_usd']:.4f}"
        )
    print(f"  {'TOTAL':18}  {'':>21}  cost=${total:.4f}")

    print("\n--- Circuit breaker states ---")
    for agent_id, state in get_circuit_breaker_registry().get_all_states().items():
        print(f"  {agent_id:18}  state={state['state']:10}  failures={state['consecutive_failures']}")

    # Memory manager demo
    print("\n--- Session memory (parallel agent isolation) ---")
    mm = get_memory_manager()
    mm.set_shared("alerts", ["low_stock_SKU_42"])

    s1 = mm.create_session("agent_a")
    s2 = mm.create_session("agent_b")
    s1.update("alerts", s1.shared_snapshot["alerts"] + ["SKU_87"])
    s2.update("alerts", s2.shared_snapshot["alerts"] + ["SKU_99"])
    mm.commit_session(s1)
    result = mm.commit_session(s2)  # conflict -- resolved via LAST_WRITE_WINS by default
    print(f"  conflicts: {result['conflicts']}")
    print(f"  final alerts: {mm.get_shared('alerts')}")


if __name__ == "__main__":
    main()
