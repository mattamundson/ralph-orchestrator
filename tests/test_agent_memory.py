"""
Test suite for Agent Memory functionality

Validates:
- Session-based memory isolation
- Conflict detection and resolution
- Window memory compression
- Message management
"""

import pytest
from ralph_orchestrator.agent_memory import (
    MemoryManager,
    WindowMemory,
    ConflictResolution,
    Message,
)


class TestMemoryManager:
    """Test session-based memory management"""

    def test_create_session(self):
        """Should create isolated session"""
        manager = MemoryManager()
        manager.set_shared("key1", "value1")

        session = manager.create_session("agent1")

        assert session.agent_id == "agent1"
        assert session.session_id is not None
        assert session.shared_snapshot["key1"] == "value1"
        assert session.committed == False

    def test_session_isolation(self):
        """Sessions should have isolated snapshots"""
        manager = MemoryManager()
        manager.set_shared("counter", 0)

        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        # Each session gets a copy of shared state
        assert session1.shared_snapshot["counter"] == 0
        assert session2.shared_snapshot["counter"] == 0

        # Modifying one snapshot doesn't affect the other
        session1.shared_snapshot["counter"] = 10
        assert session2.shared_snapshot["counter"] == 0

    def test_commit_without_conflicts(self):
        """Should commit changes without conflicts"""
        manager = MemoryManager()
        manager.set_shared("key1", "original")

        session = manager.create_session("agent1")
        session.update("key1", "updated")

        result = manager.commit_session(session)

        assert len(result["conflicts"]) == 0
        assert "key1" in result["merged"]
        assert manager.get_shared("key1") == "updated"
        assert session.committed == True

    def test_conflict_detection(self):
        """Should detect conflicts from concurrent updates"""
        manager = MemoryManager()
        manager.set_shared("key1", "original")

        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        # Both sessions start with same value
        assert session1.shared_snapshot["key1"] == "original"
        assert session2.shared_snapshot["key1"] == "original"

        # Session1 commits first
        session1.update("key1", "updated_by_agent1")
        manager.commit_session(session1)

        # Session2 tries to commit different value
        session2.update("key1", "updated_by_agent2")
        result = manager.commit_session(session2)

        # Should detect conflict
        assert "key1" in result["conflicts"]

    def test_last_write_wins_resolution(self):
        """LAST_WRITE_WINS should keep most recent update"""
        manager = MemoryManager(conflict_resolution=ConflictResolution.LAST_WRITE_WINS)
        manager.set_shared("key1", "original")

        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        session1.update("key1", "first")
        manager.commit_session(session1)

        session2.update("key1", "second")
        manager.commit_session(session2)

        assert manager.get_shared("key1") == "second"

    def test_first_write_wins_resolution(self):
        """FIRST_WRITE_WINS should keep first update"""
        manager = MemoryManager(conflict_resolution=ConflictResolution.FIRST_WRITE_WINS)
        manager.set_shared("key1", "original")

        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        session1.update("key1", "first")
        manager.commit_session(session1)

        session2.update("key1", "second")
        manager.commit_session(session2)

        assert manager.get_shared("key1") == "first"

    def test_array_merge_resolution(self):
        """MERGE_ARRAYS should combine array values"""
        manager = MemoryManager(conflict_resolution=ConflictResolution.MERGE_ARRAYS)
        manager.set_shared("items", [1, 2, 3])

        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        session1.update("items", [1, 2, 3, 4])
        manager.commit_session(session1)

        session2.update("items", [1, 2, 3, 5])
        manager.commit_session(session2)

        result = manager.get_shared("items")
        assert set(result) == {1, 2, 3, 4, 5}

    def test_error_on_conflict_resolution(self):
        """ERROR_ON_CONFLICT should raise exception"""
        manager = MemoryManager(conflict_resolution=ConflictResolution.ERROR_ON_CONFLICT)
        manager.set_shared("key1", "original")

        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        session1.update("key1", "first")
        manager.commit_session(session1)

        session2.update("key1", "second")

        with pytest.raises(ValueError):
            manager.commit_session(session2)

    def test_local_state_isolation(self):
        """Local state should not be merged to shared"""
        manager = MemoryManager()

        session = manager.create_session("agent1")
        session.local_state["private_data"] = "secret"

        manager.commit_session(session)

        # Local state should not appear in shared state
        assert manager.get_shared("private_data") is None

    def test_clear_shared_state(self):
        """Should clear all shared state"""
        manager = MemoryManager()
        manager.set_shared("key1", "value1")
        manager.set_shared("key2", "value2")

        manager.clear_shared()

        assert len(manager.shared_state) == 0


class TestWindowMemory:
    """Test window memory with compression"""

    def test_add_message(self):
        """Should add messages to window"""
        memory = WindowMemory(max_messages=10)

        memory.add_message("user", "Hello")
        memory.add_message("assistant", "Hi there!")

        assert len(memory.messages) == 2

    def test_max_messages_limit(self):
        """Should respect max_messages limit"""
        memory = WindowMemory(max_messages=5)

        for i in range(10):
            memory.add_message("user", f"Message {i}")

        # Should only keep last 5
        assert len(memory.messages) <= 5

    def test_should_compress_detection(self):
        """should_compress() is True exactly when len(messages) >= max_messages.

        Note: add_message() auto-invokes compress() at the boundary, which
        shrinks the window back below max. We exercise the predicate directly
        rather than via the side-effecting add_message() path.
        """
        memory = WindowMemory(max_messages=5)
        assert not memory.should_compress()

        # Populate the deque directly to bypass add_message's auto-compress.
        for i in range(4):
            memory.messages.append(Message(role="user", content=f"Message {i}"))
        assert not memory.should_compress()

        memory.messages.append(Message(role="user", content="Message 5"))
        assert memory.should_compress()

    def test_compression(self):
        """Compression produces a summary and shrinks the window."""
        memory = WindowMemory(max_messages=9, compression_ratio=0.33)

        # Filling to max_messages via add_message triggers ONE auto-compression
        # on the 9th insert (should_compress becomes True when len == max).
        for i in range(9):
            memory.add_message("user", f"Message {i}")

        assert memory.compressed_summary is not None
        assert memory.compression_count >= 1
        assert len(memory.messages) < 9

    def test_get_context(self):
        """Should return context for LLM"""
        memory = WindowMemory()

        memory.add_message("user", "What's the weather?")
        memory.add_message("assistant", "It's sunny today.")

        context = memory.get_context()

        assert len(context) == 2
        assert context[0]["role"] == "user"
        assert context[1]["role"] == "assistant"

    def test_get_context_with_summary(self):
        """Should include compressed summary in context"""
        memory = WindowMemory(max_messages=5, compression_ratio=0.5)

        # Add messages to trigger compression
        for i in range(6):
            memory.add_message("user", f"Message {i}")

        memory.compress()

        context = memory.get_context(include_summary=True)

        # First message should be the summary
        assert context[0]["role"] == "system"
        assert "Previous conversation summary" in context[0]["content"]

    def test_get_stats(self):
        """Should return memory statistics"""
        memory = WindowMemory(max_messages=10)

        for i in range(5):
            memory.add_message("user", f"Message {i}", tokens=100)

        stats = memory.get_stats()

        assert stats["current_messages"] == 5
        assert stats["max_messages"] == 10
        assert stats["total_processed"] == 5
        assert stats["utilization_percent"] == 50

    def test_clear(self):
        """Should clear all messages"""
        memory = WindowMemory()

        memory.add_message("user", "Hello")
        memory.add_message("assistant", "Hi")

        memory.clear()

        assert len(memory.messages) == 0
        assert memory.compressed_summary is None

    def test_token_tracking(self):
        """Should track tokens per message"""
        memory = WindowMemory()

        memory.add_message("user", "Hello", tokens=10)
        memory.add_message("assistant", "Hi there!", tokens=15)

        stats = memory.get_stats()

        assert stats["total_tokens"] == 25


class TestMemoryIntegration:
    """Integration tests for memory patterns"""

    def test_parallel_agent_execution(self):
        """Test memory isolation for parallel agents"""
        manager = MemoryManager()
        manager.set_shared("processed_items", [])

        # Two agents run in parallel
        session1 = manager.create_session("agent1")
        session2 = manager.create_session("agent2")

        # Each processes different items
        items1 = session1.shared_snapshot.get("processed_items", []).copy()
        items1.extend(["item1", "item2"])
        session1.update("processed_items", items1)

        items2 = session2.shared_snapshot.get("processed_items", []).copy()
        items2.extend(["item3", "item4"])
        session2.update("processed_items", items2)

        # Commit both
        manager.commit_session(session1)
        manager.commit_session(session2, resolution=ConflictResolution.MERGE_ARRAYS)

        # Should have all items
        final_items = manager.get_shared("processed_items")
        assert set(final_items) == {"item1", "item2", "item3", "item4"}

    def test_long_conversation_flow(self):
        """Test window memory in long conversation"""
        memory = WindowMemory(max_messages=10, compression_ratio=0.3)

        # Simulate long conversation
        for i in range(20):
            memory.add_message("user", f"User message {i}", tokens=50)
            memory.add_message("assistant", f"Assistant response {i}", tokens=100)

        stats = memory.get_stats()

        # Should have compressed multiple times
        assert stats["compression_count"] > 0
        assert stats["current_messages"] <= 10
        assert stats["has_summary"] == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
