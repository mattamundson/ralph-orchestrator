"""
Circuit Breaker Pattern for Agent Fault Tolerance

Prevents cascading failures when agents are unhealthy by:
- Tracking consecutive failure counts per agent
- Opening circuit after threshold (default: 3 failures)
- Auto-recovering after cooldown period (default: 5 minutes)
- Logging all state transitions for debugging

Based on "Agents 201" production patterns.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, Optional


logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states following standard pattern"""
    CLOSED = "closed"        # Normal operation, requests pass through
    OPEN = "open"           # Failures exceeded threshold, blocking requests
    HALF_OPEN = "half_open" # Testing if agent has recovered


@dataclass
class CircuitMetrics:
    """Metrics for a single agent's circuit breaker"""
    agent_id: str
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    consecutive_failures: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None
    circuit_opened_at: Optional[datetime] = None
    total_state_changes: int = 0

    def reset(self):
        """Reset counters after successful recovery"""
        self.consecutive_failures = 0
        self.circuit_opened_at = None


class CircuitBreaker:
    """
    Circuit Breaker for Agent Fault Tolerance

    Usage:
        cb = CircuitBreaker("inventory_agent")

        if cb.is_available():
            try:
                result = await agent.execute()
                cb.record_success()
            except Exception as e:
                cb.record_failure()
                raise
        else:
            logger.warning(f"Circuit open for {agent_id}, skipping")

    Configuration:
        failure_threshold: Number of consecutive failures before opening (default: 3)
        cooldown_seconds: Time to wait before attempting recovery (default: 300 = 5 min)
        half_open_timeout: Time to wait in half-open before closing (default: 60)
    """

    def __init__(
        self,
        agent_id: str,
        failure_threshold: int = 3,
        cooldown_seconds: int = 300,  # 5 minutes
        half_open_timeout: int = 60   # 1 minute
    ):
        self.agent_id = agent_id
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.half_open_timeout = half_open_timeout

        self.metrics = CircuitMetrics(agent_id=agent_id)

        logger.info(
            "circuit_breaker_created",
            extra={
                "agent_id": agent_id,
                "failure_threshold": failure_threshold,
                "cooldown_seconds": cooldown_seconds
            }
        )

    def is_available(self) -> bool:
        """
        Check if agent is available for execution

        Returns:
            True if requests should be allowed through
            False if circuit is open and requests should be blocked
        """
        state = self.metrics.state

        if state == CircuitState.CLOSED:
            return True

        elif state == CircuitState.OPEN:
            # Check if cooldown period has elapsed
            if self._should_attempt_reset():
                self._transition_to_half_open()
                return True
            return False

        elif state == CircuitState.HALF_OPEN:
            return True

        return False

    def record_success(self):
        """Record successful agent execution"""
        self.metrics.success_count += 1
        self.metrics.last_success_time = datetime.now()

        state_before = self.metrics.state

        if self.metrics.state == CircuitState.HALF_OPEN:
            # Success in half-open state means recovery is complete
            self._transition_to_closed()
            logger.info(
                "circuit_breaker_recovered",
                extra={
                    "agent_id": self.agent_id,
                    "consecutive_failures_before": self.metrics.consecutive_failures,
                    "success_count": self.metrics.success_count
                }
            )

        elif self.metrics.state == CircuitState.CLOSED:
            # Normal success in closed state resets failure counter
            self.metrics.consecutive_failures = 0

    def record_failure(self):
        """Record failed agent execution"""
        self.metrics.failure_count += 1
        self.metrics.consecutive_failures += 1
        self.metrics.last_failure_time = datetime.now()

        logger.warning(
            "circuit_breaker_failure_recorded",
            extra={
                "agent_id": self.agent_id,
                "consecutive_failures": self.metrics.consecutive_failures,
                "threshold": self.failure_threshold,
                "state": self.metrics.state.value
            }
        )

        # Check if threshold exceeded
        if self.metrics.consecutive_failures >= self.failure_threshold:
            if self.metrics.state != CircuitState.OPEN:
                self._transition_to_open()

    def force_open(self):
        """Manually open circuit (for administrative actions)"""
        logger.warning(
            "circuit_breaker_forced_open",
            extra={"agent_id": self.agent_id}
        )
        self._transition_to_open()

    def force_close(self):
        """Manually close circuit (for administrative recovery)"""
        logger.info(
            "circuit_breaker_forced_close",
            extra={"agent_id": self.agent_id}
        )
        self._transition_to_closed()

    def get_state(self) -> Dict:
        """Get current circuit breaker state for monitoring"""
        return {
            "agent_id": self.agent_id,
            "state": self.metrics.state.value,
            "consecutive_failures": self.metrics.consecutive_failures,
            "total_failures": self.metrics.failure_count,
            "total_successes": self.metrics.success_count,
            "last_failure": self.metrics.last_failure_time.isoformat() if self.metrics.last_failure_time else None,
            "last_success": self.metrics.last_success_time.isoformat() if self.metrics.last_success_time else None,
            "circuit_opened_at": self.metrics.circuit_opened_at.isoformat() if self.metrics.circuit_opened_at else None,
            "total_state_changes": self.metrics.total_state_changes,
            "configuration": {
                "failure_threshold": self.failure_threshold,
                "cooldown_seconds": self.cooldown_seconds,
                "half_open_timeout": self.half_open_timeout
            }
        }

    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset"""
        if not self.metrics.circuit_opened_at:
            return False

        cooldown_elapsed = datetime.now() >= (
            self.metrics.circuit_opened_at + timedelta(seconds=self.cooldown_seconds)
        )
        return cooldown_elapsed

    def _transition_to_open(self):
        """Transition to OPEN state"""
        old_state = self.metrics.state
        self.metrics.state = CircuitState.OPEN
        self.metrics.circuit_opened_at = datetime.now()
        self.metrics.total_state_changes += 1

        logger.error(
            "circuit_breaker_opened",
            extra={
                "agent_id": self.agent_id,
                "consecutive_failures": self.metrics.consecutive_failures,
                "previous_state": old_state.value,
                "cooldown_seconds": self.cooldown_seconds
            }
        )

    def _transition_to_half_open(self):
        """Transition to HALF_OPEN state"""
        old_state = self.metrics.state
        self.metrics.state = CircuitState.HALF_OPEN
        self.metrics.total_state_changes += 1

        logger.info(
            "circuit_breaker_half_open",
            extra={
                "agent_id": self.agent_id,
                "previous_state": old_state.value,
                "testing_recovery": True
            }
        )

    def _transition_to_closed(self):
        """Transition to CLOSED state (normal operation)"""
        old_state = self.metrics.state
        self.metrics.state = CircuitState.CLOSED
        self.metrics.reset()
        self.metrics.total_state_changes += 1

        logger.info(
            "circuit_breaker_closed",
            extra={
                "agent_id": self.agent_id,
                "previous_state": old_state.value,
                "status": "recovered"
            }
        )


class CircuitBreakerRegistry:
    """
    Global registry for managing circuit breakers across all agents

    Usage:
        registry = CircuitBreakerRegistry()
        cb = registry.get_breaker("inventory_agent")

        if cb.is_available():
            # ... execute agent
    """

    def __init__(
        self,
        default_failure_threshold: int = 3,
        default_cooldown_seconds: int = 300
    ):
        self.breakers: Dict[str, CircuitBreaker] = {}
        self.default_failure_threshold = default_failure_threshold
        self.default_cooldown_seconds = default_cooldown_seconds

        logger.info(
            "circuit_breaker_registry_created",
            extra={
                "default_failure_threshold": default_failure_threshold,
                "default_cooldown_seconds": default_cooldown_seconds
            }
        )

    def get_breaker(self, agent_id: str) -> CircuitBreaker:
        """Get or create circuit breaker for agent"""
        if agent_id not in self.breakers:
            self.breakers[agent_id] = CircuitBreaker(
                agent_id=agent_id,
                failure_threshold=self.default_failure_threshold,
                cooldown_seconds=self.default_cooldown_seconds
            )
        return self.breakers[agent_id]

    def get_all_states(self) -> Dict[str, Dict]:
        """Get states of all circuit breakers"""
        return {
            agent_id: breaker.get_state()
            for agent_id, breaker in self.breakers.items()
        }

    def get_open_circuits(self) -> list:
        """Get list of agents with open circuits"""
        return [
            agent_id
            for agent_id, breaker in self.breakers.items()
            if breaker.metrics.state == CircuitState.OPEN
        ]

    def force_reset_all(self):
        """Force reset all circuit breakers (for testing/recovery)"""
        logger.warning("circuit_breaker_registry_reset_all")
        for breaker in self.breakers.values():
            breaker.force_close()


# Global registry instance
_global_registry: Optional[CircuitBreakerRegistry] = None


def get_circuit_breaker_registry() -> CircuitBreakerRegistry:
    """Get global circuit breaker registry singleton"""
    global _global_registry
    if _global_registry is None:
        _global_registry = CircuitBreakerRegistry()
    return _global_registry
