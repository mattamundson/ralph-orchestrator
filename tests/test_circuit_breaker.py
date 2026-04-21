"""
Test suite for Circuit Breaker functionality

Validates:
- Circuit state transitions
- Failure threshold triggering
- Cooldown and auto-recovery
- Manual reset operations
"""

import pytest
import time
from datetime import datetime, timedelta
from ralph_orchestrator.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
    get_circuit_breaker_registry,
)


class TestCircuitBreaker:
    """Test circuit breaker functionality"""

    def test_initial_state(self):
        """Circuit breaker should start in CLOSED state"""
        cb = CircuitBreaker("test_agent")

        assert cb.metrics.state == CircuitState.CLOSED
        assert cb.is_available() == True
        assert cb.metrics.consecutive_failures == 0

    def test_single_failure_does_not_open(self):
        """Single failure should not open circuit"""
        cb = CircuitBreaker("test_agent", failure_threshold=3)

        cb.record_failure()

        assert cb.metrics.state == CircuitState.CLOSED
        assert cb.metrics.consecutive_failures == 1
        assert cb.is_available() == True

    def test_threshold_failures_open_circuit(self):
        """Circuit should open after threshold failures"""
        cb = CircuitBreaker("test_agent", failure_threshold=3)

        cb.record_failure()
        cb.record_failure()
        cb.record_failure()

        assert cb.metrics.state == CircuitState.OPEN
        assert cb.is_available() == False

    def test_success_resets_failure_count(self):
        """Success should reset consecutive failure count"""
        cb = CircuitBreaker("test_agent", failure_threshold=3)

        cb.record_failure()
        cb.record_failure()
        assert cb.metrics.consecutive_failures == 2

        cb.record_success()
        assert cb.metrics.consecutive_failures == 0
        assert cb.metrics.state == CircuitState.CLOSED

    def test_open_circuit_blocks_requests(self):
        """Open circuit should block requests"""
        cb = CircuitBreaker("test_agent", failure_threshold=2)

        cb.record_failure()
        cb.record_failure()

        assert cb.metrics.state == CircuitState.OPEN
        assert cb.is_available() == False

    def test_cooldown_transition_to_half_open(self):
        """After cooldown, circuit should transition to HALF_OPEN"""
        cb = CircuitBreaker("test_agent", failure_threshold=2, cooldown_seconds=1)

        # Open the circuit
        cb.record_failure()
        cb.record_failure()
        assert cb.metrics.state == CircuitState.OPEN

        # Wait for cooldown
        time.sleep(1.1)

        # Check availability (should transition to HALF_OPEN)
        assert cb.is_available() == True
        assert cb.metrics.state == CircuitState.HALF_OPEN

    def test_half_open_success_closes_circuit(self):
        """Success in HALF_OPEN state should close circuit"""
        cb = CircuitBreaker("test_agent", failure_threshold=2, cooldown_seconds=1)

        # Open the circuit
        cb.record_failure()
        cb.record_failure()

        # Wait for cooldown and transition to HALF_OPEN
        time.sleep(1.1)
        cb.is_available()

        assert cb.metrics.state == CircuitState.HALF_OPEN

        # Successful call should close circuit
        cb.record_success()
        assert cb.metrics.state == CircuitState.CLOSED
        assert cb.metrics.consecutive_failures == 0

    def test_half_open_failure_reopens_circuit(self):
        """Failure in HALF_OPEN state should reopen circuit"""
        cb = CircuitBreaker("test_agent", failure_threshold=2, cooldown_seconds=1)

        # Open the circuit
        cb.record_failure()
        cb.record_failure()

        # Wait for cooldown and transition to HALF_OPEN
        time.sleep(1.1)
        cb.is_available()

        assert cb.metrics.state == CircuitState.HALF_OPEN

        # Failed call should reopen circuit
        cb.record_failure()
        assert cb.metrics.state == CircuitState.OPEN

    def test_force_open(self):
        """Manual open should work from any state"""
        cb = CircuitBreaker("test_agent")

        assert cb.metrics.state == CircuitState.CLOSED

        cb.force_open()

        assert cb.metrics.state == CircuitState.OPEN
        assert cb.is_available() == False

    def test_force_close(self):
        """Manual close should work from any state"""
        cb = CircuitBreaker("test_agent", failure_threshold=2)

        # Open the circuit
        cb.record_failure()
        cb.record_failure()
        assert cb.metrics.state == CircuitState.OPEN

        # Force close
        cb.force_close()

        assert cb.metrics.state == CircuitState.CLOSED
        assert cb.metrics.consecutive_failures == 0
        assert cb.is_available() == True

    def test_get_state_returns_complete_info(self):
        """get_state should return comprehensive state info"""
        cb = CircuitBreaker("test_agent", failure_threshold=3)

        cb.record_failure()
        state = cb.get_state()

        assert state["agent_id"] == "test_agent"
        assert state["state"] == "closed"
        assert state["consecutive_failures"] == 1
        assert "configuration" in state
        assert state["configuration"]["failure_threshold"] == 3

    def test_metrics_tracking(self):
        """Circuit breaker should track all metrics"""
        cb = CircuitBreaker("test_agent")

        cb.record_success()
        cb.record_success()
        cb.record_failure()

        assert cb.metrics.success_count == 2
        assert cb.metrics.failure_count == 1
        assert cb.metrics.last_success_time is not None
        assert cb.metrics.last_failure_time is not None


class TestCircuitBreakerRegistry:
    """Test circuit breaker registry"""

    def test_registry_creates_breakers_on_demand(self):
        """Registry should create breakers on first access"""
        registry = CircuitBreakerRegistry()

        breaker = registry.get_breaker("agent1")

        assert breaker is not None
        assert breaker.agent_id == "agent1"
        assert "agent1" in registry.breakers

    def test_registry_reuses_breakers(self):
        """Registry should reuse existing breakers"""
        registry = CircuitBreakerRegistry()

        breaker1 = registry.get_breaker("agent1")
        breaker2 = registry.get_breaker("agent1")

        assert breaker1 is breaker2

    def test_get_all_states(self):
        """Registry should return all breaker states"""
        registry = CircuitBreakerRegistry()

        registry.get_breaker("agent1")
        registry.get_breaker("agent2")

        states = registry.get_all_states()

        assert len(states) == 2
        assert "agent1" in states
        assert "agent2" in states

    def test_get_open_circuits(self):
        """Registry should identify open circuits"""
        registry = CircuitBreakerRegistry(default_failure_threshold=2)

        cb1 = registry.get_breaker("agent1")
        cb2 = registry.get_breaker("agent2")

        # Open agent1's circuit
        cb1.record_failure()
        cb1.record_failure()

        open_circuits = registry.get_open_circuits()

        assert len(open_circuits) == 1
        assert "agent1" in open_circuits
        assert "agent2" not in open_circuits

    def test_force_reset_all(self):
        """Registry should be able to reset all breakers"""
        registry = CircuitBreakerRegistry(default_failure_threshold=2)

        cb1 = registry.get_breaker("agent1")
        cb2 = registry.get_breaker("agent2")

        # Open both circuits
        cb1.record_failure()
        cb1.record_failure()
        cb2.record_failure()
        cb2.record_failure()

        assert len(registry.get_open_circuits()) == 2

        # Reset all
        registry.force_reset_all()

        assert len(registry.get_open_circuits()) == 0
        assert cb1.metrics.state == CircuitState.CLOSED
        assert cb2.metrics.state == CircuitState.CLOSED


class TestCircuitBreakerIntegration:
    """Integration tests simulating real agent usage"""

    def test_typical_failure_scenario(self):
        """Typical CLOSED -> OPEN -> HALF_OPEN -> CLOSED recovery cycle.

        Note: this breaker tracks *consecutive* failures — an intermediate
        success resets the counter. We use failure_threshold=2 and a
        contiguous failure streak to exercise the threshold trip.
        """
        cb = CircuitBreaker("inventory_agent", failure_threshold=2, cooldown_seconds=2)

        # Normal operation
        for _ in range(5):
            cb.record_success()

        assert cb.metrics.state == CircuitState.CLOSED

        # An isolated failure followed by success does NOT open the circuit —
        # the success resets the consecutive-failure counter.
        cb.record_failure()
        cb.record_success()
        assert cb.metrics.state == CircuitState.CLOSED

        # Two failures in a row (>= threshold) DOES open it.
        cb.record_failure()
        cb.record_failure()

        assert cb.metrics.state == CircuitState.OPEN
        assert not cb.is_available()

        # Wait for cooldown
        time.sleep(2.1)

        # Should transition to half-open
        assert cb.is_available()
        assert cb.metrics.state == CircuitState.HALF_OPEN

        # Recovery successful
        cb.record_success()
        assert cb.metrics.state == CircuitState.CLOSED

    def test_concurrent_agent_isolation(self):
        """Test that different agents have isolated circuit breakers"""
        registry = CircuitBreakerRegistry(default_failure_threshold=2)

        cb1 = registry.get_breaker("agent1")
        cb2 = registry.get_breaker("agent2")

        # Agent1 fails
        cb1.record_failure()
        cb1.record_failure()

        # Agent2 succeeds
        cb2.record_success()

        # Only agent1 should have open circuit
        assert cb1.metrics.state == CircuitState.OPEN
        assert cb2.metrics.state == CircuitState.CLOSED


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
