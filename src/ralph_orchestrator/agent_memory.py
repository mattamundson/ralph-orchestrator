"""
Agent Memory Management for Parallel Agent Coordination

Provides two key memory patterns:
1. Session-Based Memory: Isolates parallel agent state to prevent race conditions
2. Window Memory Compression: Prevents context overflow in long conversations

Based on "Agents 201" production patterns.
"""

import copy
import json
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


logger = logging.getLogger(__name__)


class ConflictResolution(Enum):
    """Conflict resolution strategies for merging sessions"""
    LAST_WRITE_WINS = "last_write_wins"  # Most recent update wins
    FIRST_WRITE_WINS = "first_write_wins"  # First update wins
    MERGE_ARRAYS = "merge_arrays"  # Merge array values
    ERROR_ON_CONFLICT = "error_on_conflict"  # Raise error if conflict detected


@dataclass
class AgentSession:
    """
    Isolated session for a single agent execution

    Each agent gets:
    - session_id: Unique identifier
    - agent_id: Which agent owns this session
    - local_state: Private state for this agent
    - shared_snapshot: Copy of shared state at session start
    - updates: Changes to apply on commit
    - created_at: Session start time
    """
    session_id: str
    agent_id: str
    local_state: Dict[str, Any] = field(default_factory=dict)
    shared_snapshot: Dict[str, Any] = field(default_factory=dict)
    updates: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    committed: bool = False

    def update(self, key: str, value: Any):
        """Mark a key as updated in this session.

        The shared_snapshot is intentionally NOT mutated here — it must remain
        a frozen view of shared state at session-start so commit-time conflict
        detection can compare (snapshot vs current) to detect parallel writes.
        Read your own pending writes via `session.updates[key]` if needed.
        """
        self.updates[key] = value


class MemoryManager:
    """
    Session-Based Memory Manager for Parallel Agent Coordination

    Prevents race conditions when multiple agents run in parallel by:
    - Giving each agent an isolated session with a snapshot of shared state
    - Tracking updates per session
    - Merging changes back with conflict detection
    - Providing flexible conflict resolution strategies

    Usage:
        manager = MemoryManager()

        # Start agent execution
        session = manager.create_session("inventory_agent")

        # Agent reads from snapshot
        current_alerts = session.shared_snapshot.get("alerts", [])

        # Agent makes updates
        session.update("alerts", new_alerts)
        session.local_state["processed_count"] = 10

        # Commit changes (with conflict resolution)
        manager.commit_session(session)
    """

    def __init__(
        self,
        conflict_resolution: ConflictResolution = ConflictResolution.LAST_WRITE_WINS
    ):
        self.shared_state: Dict[str, Any] = {}
        self.active_sessions: Dict[str, AgentSession] = {}
        self.conflict_resolution = conflict_resolution

        logger.info(
            "memory_manager_initialized",
            extra={"conflict_resolution": conflict_resolution.value}
        )

    def create_session(self, agent_id: str) -> AgentSession:
        """
        Create isolated session for agent execution

        Args:
            agent_id: Agent identifier

        Returns:
            AgentSession with snapshot of shared state
        """
        session_id = str(uuid.uuid4())

        # Deep copy shared state to prevent accidental mutations
        shared_snapshot = copy.deepcopy(self.shared_state)

        session = AgentSession(
            session_id=session_id,
            agent_id=agent_id,
            shared_snapshot=shared_snapshot
        )

        self.active_sessions[session_id] = session

        logger.info(
            "memory_session_created",
            extra={
                "session_id": session_id,
                "agent_id": agent_id,
                "shared_keys": list(shared_snapshot.keys())
            }
        )

        return session

    def commit_session(
        self,
        session: AgentSession,
        resolution: Optional[ConflictResolution] = None
    ) -> Dict[str, List[str]]:
        """
        Merge session changes back to shared state

        Args:
            session: Session to commit
            resolution: Override default conflict resolution

        Returns:
            Dict with "conflicts" and "merged" keys listing affected keys
        """
        if session.committed:
            logger.warning(
                "memory_session_already_committed",
                extra={"session_id": session.session_id}
            )
            return {"conflicts": [], "merged": []}

        resolution = resolution or self.conflict_resolution

        conflicts = []
        merged = []

        for key, new_value in session.updates.items():
            # Check if key was modified by another session since snapshot
            snapshot_value = session.shared_snapshot.get(key)
            current_value = self.shared_state.get(key)

            has_conflict = (
                key in self.shared_state and
                current_value != snapshot_value and
                current_value != new_value
            )

            if has_conflict:
                conflicts.append(key)

                if resolution == ConflictResolution.ERROR_ON_CONFLICT:
                    logger.error(
                        "memory_conflict_detected",
                        extra={
                            "session_id": session.session_id,
                            "agent_id": session.agent_id,
                            "key": key
                        }
                    )
                    raise ValueError(
                        f"Conflict detected for key '{key}' in session {session.session_id}"
                    )

                elif resolution == ConflictResolution.FIRST_WRITE_WINS:
                    # Keep current value, ignore session update
                    logger.warning(
                        "memory_conflict_resolved_first_write",
                        extra={
                            "session_id": session.session_id,
                            "key": key,
                            "kept_value": "current"
                        }
                    )
                    continue

                elif resolution == ConflictResolution.MERGE_ARRAYS:
                    # Try to merge if both are arrays
                    if isinstance(current_value, list) and isinstance(new_value, list):
                        # Merge arrays, removing duplicates
                        merged_value = list(set(current_value + new_value))
                        self.shared_state[key] = merged_value
                        merged.append(key)
                        logger.info(
                            "memory_conflict_resolved_array_merge",
                            extra={
                                "session_id": session.session_id,
                                "key": key,
                                "original_count": len(current_value),
                                "added_count": len(new_value),
                                "merged_count": len(merged_value)
                            }
                        )
                        continue

                # LAST_WRITE_WINS (default) or fallback
                self.shared_state[key] = new_value
                merged.append(key)
                logger.warning(
                    "memory_conflict_resolved_last_write",
                    extra={
                        "session_id": session.session_id,
                        "key": key
                    }
                )

            else:
                # No conflict, apply update
                self.shared_state[key] = new_value
                merged.append(key)

        # Mark session as committed
        session.committed = True

        # Remove from active sessions
        if session.session_id in self.active_sessions:
            del self.active_sessions[session.session_id]

        logger.info(
            "memory_session_committed",
            extra={
                "session_id": session.session_id,
                "agent_id": session.agent_id,
                "updates_count": len(session.updates),
                "conflicts_count": len(conflicts),
                "merged_count": len(merged)
            }
        )

        return {
            "conflicts": conflicts,
            "merged": merged
        }

    def get_snapshot(self) -> Dict[str, Any]:
        """Get snapshot of current shared state (read-only)"""
        return copy.deepcopy(self.shared_state)

    def set_shared(self, key: str, value: Any):
        """Directly set shared state (use sparingly)"""
        self.shared_state[key] = value
        logger.debug(
            "memory_shared_state_updated",
            extra={"key": key}
        )

    def get_shared(self, key: str, default: Any = None) -> Any:
        """Get value from shared state"""
        return self.shared_state.get(key, default)

    def clear_shared(self):
        """Clear all shared state"""
        keys_cleared = list(self.shared_state.keys())
        self.shared_state.clear()

        logger.info(
            "memory_shared_state_cleared",
            extra={"keys_cleared": len(keys_cleared)}
        )


@dataclass
class Message:
    """A single message in conversation history"""
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    tokens: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class WindowMemory:
    """
    Sliding Window Memory with Compression

    Prevents context overflow in long conversations by:
    - Maintaining a sliding window of recent messages (default: 50)
    - Compressing oldest messages when limit is reached
    - Preserving critical context via summarization
    - Tracking token usage to stay within model limits

    Usage:
        memory = WindowMemory(max_messages=50)

        # Add messages
        memory.add_message("user", "What's the inventory status?")
        memory.add_message("assistant", "Current inventory: 1250 items...")

        # Get recent context for LLM
        context = memory.get_context()

        # Check if compression needed
        if memory.should_compress():
            memory.compress()
    """

    def __init__(
        self,
        max_messages: int = 50,
        compression_ratio: float = 0.33  # Compress oldest 1/3 when full
    ):
        self.max_messages = max_messages
        self.compression_ratio = compression_ratio

        self.messages: deque[Message] = deque(maxlen=max_messages)
        self.compressed_summary: Optional[str] = None
        self.total_messages_processed = 0
        self.compression_count = 0

        logger.info(
            "window_memory_initialized",
            extra={
                "max_messages": max_messages,
                "compression_ratio": compression_ratio
            }
        )

    def add_message(
        self,
        role: str,
        content: str,
        tokens: Optional[int] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Add message to window

        Args:
            role: "user", "assistant", or "system"
            content: Message content
            tokens: Optional token count
            metadata: Optional metadata dict
        """
        message = Message(
            role=role,
            content=content,
            tokens=tokens,
            metadata=metadata or {}
        )

        self.messages.append(message)
        self.total_messages_processed += 1

        logger.debug(
            "window_memory_message_added",
            extra={
                "role": role,
                "tokens": tokens,
                "total_messages": len(self.messages)
            }
        )

        # Auto-compress if needed
        if self.should_compress():
            logger.info("window_memory_auto_compressing")
            self.compress()

    def should_compress(self) -> bool:
        """Check if compression is needed"""
        return len(self.messages) >= self.max_messages

    def compress(self, summarizer_fn: Optional[callable] = None):
        """
        Compress oldest messages

        Args:
            summarizer_fn: Optional function to generate summary
                          If not provided, uses simple concatenation
        """
        if len(self.messages) == 0:
            return

        # Calculate how many messages to compress
        compress_count = int(len(self.messages) * self.compression_ratio)
        if compress_count == 0:
            compress_count = 1

        # Extract messages to compress
        to_compress = []
        for _ in range(compress_count):
            if len(self.messages) > 0:
                to_compress.append(self.messages.popleft())

        # Generate summary
        if summarizer_fn:
            summary = summarizer_fn(to_compress)
        else:
            summary = self._simple_summarize(to_compress)

        # Prepend to existing summary or create new
        if self.compressed_summary:
            self.compressed_summary = f"{self.compressed_summary}\n\n{summary}"
        else:
            self.compressed_summary = summary

        self.compression_count += 1

        logger.info(
            "window_memory_compressed",
            extra={
                "compressed_messages": len(to_compress),
                "remaining_messages": len(self.messages),
                "compression_count": self.compression_count,
                "summary_length": len(summary)
            }
        )

    def get_context(
        self,
        include_summary: bool = True,
        max_tokens: Optional[int] = None
    ) -> List[Dict]:
        """
        Get conversation context for LLM

        Args:
            include_summary: Whether to include compressed summary
            max_tokens: Optional token limit (will truncate if needed)

        Returns:
            List of message dicts suitable for LLM context
        """
        context = []

        # Add compressed summary as system message
        if include_summary and self.compressed_summary:
            context.append({
                "role": "system",
                "content": f"Previous conversation summary:\n{self.compressed_summary}"
            })

        # Add recent messages
        for msg in self.messages:
            context.append({
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat()
            })

        # TODO: Implement token-based truncation if max_tokens provided
        # This would require accurate token counting

        return context

    def get_stats(self) -> Dict:
        """Get memory statistics"""
        total_tokens = sum(msg.tokens for msg in self.messages if msg.tokens)

        return {
            "current_messages": len(self.messages),
            "max_messages": self.max_messages,
            "total_processed": self.total_messages_processed,
            "compression_count": self.compression_count,
            "has_summary": self.compressed_summary is not None,
            "summary_length": len(self.compressed_summary) if self.compressed_summary else 0,
            "total_tokens": total_tokens,
            "utilization_percent": (len(self.messages) / self.max_messages) * 100
        }

    def clear(self):
        """Clear all messages and summary"""
        self.messages.clear()
        self.compressed_summary = None

        logger.info("window_memory_cleared")

    def _simple_summarize(self, messages: List[Message]) -> str:
        """Simple summarization by concatenation with timestamps"""
        summary_parts = []

        for msg in messages:
            timestamp = msg.timestamp.strftime("%Y-%m-%d %H:%M")
            preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            summary_parts.append(f"[{timestamp}] {msg.role}: {preview}")

        return "\n".join(summary_parts)


# Global instances
_global_memory_manager: Optional[MemoryManager] = None
_global_window_memory: Optional[WindowMemory] = None


def get_memory_manager() -> MemoryManager:
    """Get global memory manager singleton"""
    global _global_memory_manager
    if _global_memory_manager is None:
        _global_memory_manager = MemoryManager()
    return _global_memory_manager


def get_window_memory() -> WindowMemory:
    """Get global window memory singleton"""
    global _global_window_memory
    if _global_window_memory is None:
        _global_window_memory = WindowMemory()
    return _global_window_memory
