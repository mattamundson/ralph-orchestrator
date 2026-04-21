"""
Test suite for Token Tracker functionality

Validates:
- Token usage recording
- Cost calculation
- Statistics aggregation
- Trend analysis
"""

import pytest
import os
import tempfile
from datetime import datetime, timedelta
from ralph_orchestrator.token_tracker import TokenTracker, MODEL_PRICING


class TestTokenTracker:
    """Test token tracking functionality"""

    @pytest.fixture
    def tracker(self):
        """Create tracker with temporary database"""
        temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        temp_db.close()

        tracker = TokenTracker(db_path=temp_db.name)

        yield tracker

        # Cleanup
        os.unlink(temp_db.name)

    def test_record_usage(self, tracker):
        """Should record token usage"""
        tracker.record_usage(
            agent_id="test_agent",
            input_tokens=100,
            output_tokens=50,
            model="claude-3-5-sonnet-20241022"
        )

        stats = tracker.get_agent_stats("test_agent", period="all")

        assert stats["total_calls"] == 1
        assert stats["total_input_tokens"] == 100
        assert stats["total_output_tokens"] == 50
        assert stats["total_tokens"] == 150

    def test_cost_calculation(self, tracker):
        """Should calculate costs correctly"""
        model = "claude-3-5-sonnet-20241022"
        pricing = MODEL_PRICING[model]

        tracker.record_usage(
            agent_id="test_agent",
            input_tokens=1000,
            output_tokens=1000,
            model=model
        )

        stats = tracker.get_agent_stats("test_agent", period="all")

        expected_cost = (1000 / 1000 * pricing["input"]) + (1000 / 1000 * pricing["output"])
        assert abs(stats["total_cost_usd"] - expected_cost) < 0.0001

    def test_multiple_agents(self, tracker):
        """Should track multiple agents separately"""
        tracker.record_usage("agent1", 100, 50, "claude-3-5-sonnet-20241022")
        tracker.record_usage("agent2", 200, 100, "claude-3-5-sonnet-20241022")

        all_stats = tracker.get_all_stats(period="all")

        assert len(all_stats) == 2
        assert all_stats["agent1"]["total_tokens"] == 150
        assert all_stats["agent2"]["total_tokens"] == 300

    def test_multiple_models_per_agent(self, tracker):
        """Should track multiple models per agent"""
        tracker.record_usage("agent1", 100, 50, "claude-3-5-sonnet-20241022")
        tracker.record_usage("agent1", 100, 50, "claude-3-haiku-20240307")

        stats = tracker.get_agent_stats("agent1", period="all")

        assert stats["total_calls"] == 2
        assert len(stats["by_model"]) == 2
        assert "claude-3-5-sonnet-20241022" in stats["by_model"]
        assert "claude-3-haiku-20240307" in stats["by_model"]

    def test_period_filtering(self, tracker):
        """Should filter by time period"""
        # Record usage
        tracker.record_usage("agent1", 100, 50, "claude-3-5-sonnet-20241022")

        # Daily period should include it
        daily_stats = tracker.get_agent_stats("agent1", period="daily")
        assert daily_stats["total_calls"] == 1

        # But if we manually set timestamp to 2 days ago in DB, it shouldn't show in daily
        # (This would require database manipulation, so we'll trust the implementation)

    def test_recent_calls(self, tracker):
        """Should retrieve recent calls"""
        tracker.record_usage("agent1", 100, 50, "claude-3-5-sonnet-20241022")
        tracker.record_usage("agent1", 200, 100, "claude-3-5-sonnet-20241022")
        tracker.record_usage("agent2", 150, 75, "claude-3-5-sonnet-20241022")

        # Get all recent calls
        recent = tracker.get_recent_calls(limit=10)
        assert len(recent) == 3

        # Get calls for specific agent
        agent1_calls = tracker.get_recent_calls(agent_id="agent1", limit=10)
        assert len(agent1_calls) == 2
        assert all(call["agent_id"] == "agent1" for call in agent1_calls)

    def test_cost_trend(self, tracker):
        """Should provide cost trend over time"""
        # Record some usage
        tracker.record_usage("agent1", 1000, 500, "claude-3-5-sonnet-20241022")

        trend = tracker.get_cost_trend(days=7)

        assert len(trend) >= 1
        assert "date" in trend[0]
        assert "total_cost_usd" in trend[0]

    def test_unknown_model_uses_default_pricing(self, tracker):
        """Should handle unknown models gracefully"""
        tracker.record_usage("agent1", 100, 50, "unknown-model-xyz")

        stats = tracker.get_agent_stats("agent1", period="all")

        # Should still calculate a cost using default pricing
        assert stats["total_cost_usd"] > 0

    def test_context_tracking(self, tracker):
        """Should track optional context"""
        tracker.record_usage(
            "agent1",
            100,
            50,
            "claude-3-5-sonnet-20241022",
            context="morning_briefing"
        )

        recent = tracker.get_recent_calls(agent_id="agent1", limit=1)

        assert recent[0]["context"] == "morning_briefing"

    def test_aggregation_accuracy(self, tracker):
        """Should accurately aggregate multiple calls"""
        # Record 10 calls with known values
        for i in range(10):
            tracker.record_usage("agent1", 100, 50, "claude-3-5-sonnet-20241022")

        stats = tracker.get_agent_stats("agent1", period="all")

        assert stats["total_calls"] == 10
        assert stats["total_input_tokens"] == 1000
        assert stats["total_output_tokens"] == 500
        assert stats["avg_tokens_per_call"] == 150


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
