"""
ralph-orchestrator — production patterns for multi-agent systems.

Five battle-tested primitives for agent orchestration:

- CircuitBreaker       — fault-tolerance via cascading-failure prevention
- TokenTracker         — per-agent LLM cost accounting (SQLite-backed)
- MemoryManager        — session-isolated shared state for parallel agents
- WindowMemory         — sliding-window conversation memory with compression
- AgentMetrics         — health scoring + interaction graph + error analytics
- create_orchestration_router — drop-in FastAPI router exposing all of the above
"""

from ralph_orchestrator.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
    get_circuit_breaker_registry,
)
from ralph_orchestrator.token_tracker import (
    MODEL_PRICING,
    TokenTracker,
    TokenUsage,
    get_token_tracker,
)
from ralph_orchestrator.agent_memory import (
    AgentSession,
    ConflictResolution,
    Message,
    MemoryManager,
    WindowMemory,
    get_memory_manager,
    get_window_memory,
)
from ralph_orchestrator.agent_metrics import (
    AgentCall,
    AgentMetrics,
    get_agent_metrics,
)

__version__ = "0.1.0"

__all__ = [
    # Circuit breaker
    "CircuitBreaker",
    "CircuitBreakerRegistry",
    "CircuitState",
    "get_circuit_breaker_registry",
    # Token tracker
    "TokenTracker",
    "TokenUsage",
    "MODEL_PRICING",
    "get_token_tracker",
    # Memory
    "AgentSession",
    "ConflictResolution",
    "Message",
    "MemoryManager",
    "WindowMemory",
    "get_memory_manager",
    "get_window_memory",
    # Metrics
    "AgentCall",
    "AgentMetrics",
    "get_agent_metrics",
]
