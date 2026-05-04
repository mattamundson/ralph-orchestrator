"""
Per-Agent Token Tracking for Cost Management

Tracks token consumption by agent for cost optimization:
- Instruments agent calls to capture input/output tokens
- Stores per-call metrics in SQLite database
- Aggregates by agent, day, week
- Provides cost estimates based on model pricing

Based on "Agents 201" production patterns.
"""

import logging
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


# Model pricing (as of Jan 2025, in USD per 1K tokens)
MODEL_PRICING = {
    "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
    "claude-3-sonnet-20240229": {"input": 0.003, "output": 0.015},
    "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
}


@dataclass
class TokenUsage:
    """Record of a single agent's token usage"""
    agent_id: str
    timestamp: datetime
    input_tokens: int
    output_tokens: int
    model: str
    cost_usd: float
    context: Optional[str] = None  # Optional context (e.g., "morning_briefing", "user_query")


class TokenTracker:
    """
    Token Tracker for Cost Management

    Usage:
        tracker = TokenTracker()

        # After LLM call
        tracker.record_usage(
            agent_id="inventory_agent",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model="claude-3-5-sonnet-20241022"
        )

        # Query statistics
        stats = tracker.get_agent_stats("inventory_agent", period="daily")
        all_stats = tracker.get_all_stats(period="weekly")
    """

    def __init__(self, db_path: Optional[str] = None, strict: bool = False):
        """
        Initialize token tracker

        Args:
            db_path: Path to SQLite database (default: ./database/metrics.db)
            strict: When True, recording usage for an unknown model raises
                ValueError instead of silently falling back to Sonnet pricing.
                Recommended for production: unknown models almost always mean
                a typo or a model that was renamed, and silent fallback hides
                cost-attribution drift. Default False for backwards compat.
        """
        if db_path is None:
            db_dir = Path(__file__).parent.parent / "database"
            db_dir.mkdir(exist_ok=True)
            db_path = str(db_dir / "metrics.db")

        self.db_path = db_path
        self.strict = strict
        self._init_database()

        logger.info(
            "token_tracker_initialized",
            extra={"db_path": self.db_path, "strict": self.strict}
        )

    def _init_database(self):
        """Initialize database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Token usage records
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS token_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                model TEXT NOT NULL,
                cost_usd REAL NOT NULL,
                context TEXT
            )
        """)

        # Create indexes for fast queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_token_agent_time
            ON token_usage(agent_id, timestamp DESC)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_token_timestamp
            ON token_usage(timestamp DESC)
        """)

        conn.commit()
        conn.close()

        logger.info("token_tracker_database_initialized")

    def record_usage(
        self,
        agent_id: str,
        input_tokens: int,
        output_tokens: int,
        model: str,
        context: Optional[str] = None
    ):
        """
        Record token usage for an agent

        Args:
            agent_id: Agent identifier
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            model: Model identifier (e.g., "claude-3-5-sonnet-20241022")
            context: Optional context string
        """
        total_tokens = input_tokens + output_tokens
        cost_usd = self._calculate_cost(input_tokens, output_tokens, model)

        usage = TokenUsage(
            agent_id=agent_id,
            timestamp=datetime.now(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
            cost_usd=cost_usd,
            context=context
        )

        # Store in database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO token_usage
            (agent_id, timestamp, input_tokens, output_tokens, total_tokens, model, cost_usd, context)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            usage.agent_id,
            usage.timestamp.isoformat(),
            usage.input_tokens,
            usage.output_tokens,
            total_tokens,
            usage.model,
            usage.cost_usd,
            usage.context
        ))

        conn.commit()
        conn.close()

        logger.info(
            "token_usage_recorded",
            extra={
                "agent_id": agent_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cost_usd": cost_usd,
                "model": model
            }
        )

    def get_agent_stats(
        self,
        agent_id: str,
        period: str = "daily"
    ) -> Dict:
        """
        Get token usage statistics for a specific agent

        Args:
            agent_id: Agent identifier
            period: "daily", "weekly", "monthly", or "all"

        Returns:
            Dict with aggregated statistics
        """
        start_time = self._get_period_start(period)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                COUNT(*) as calls,
                SUM(input_tokens) as total_input,
                SUM(output_tokens) as total_output,
                SUM(total_tokens) as total_tokens,
                SUM(cost_usd) as total_cost,
                AVG(total_tokens) as avg_tokens_per_call,
                AVG(cost_usd) as avg_cost_per_call,
                model
            FROM token_usage
            WHERE agent_id = ?
        """

        params = [agent_id]

        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time.isoformat())

        query += " GROUP BY model"

        cursor.execute(query, params)
        rows = cursor.fetchall()

        # Aggregate across models
        total_calls = 0
        total_input = 0
        total_output = 0
        total_tokens = 0
        total_cost = 0.0
        by_model = {}

        for row in rows:
            calls, inp, out, tot, cost, avg_tok, avg_cost, model = row

            total_calls += calls
            total_input += inp or 0
            total_output += out or 0
            total_tokens += tot or 0
            total_cost += cost or 0.0

            by_model[model] = {
                "calls": calls,
                "input_tokens": inp or 0,
                "output_tokens": out or 0,
                "total_tokens": tot or 0,
                "cost_usd": round(cost or 0.0, 4),
                "avg_tokens_per_call": round(avg_tok or 0, 2),
                "avg_cost_per_call": round(avg_cost or 0.0, 4)
            }

        conn.close()

        return {
            "agent_id": agent_id,
            "period": period,
            "total_calls": total_calls,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 4),
            "avg_tokens_per_call": round(total_tokens / total_calls, 2) if total_calls > 0 else 0,
            "avg_cost_per_call": round(total_cost / total_calls, 4) if total_calls > 0 else 0,
            "by_model": by_model
        }

    def get_all_stats(self, period: str = "daily") -> Dict[str, Dict]:
        """
        Get token usage statistics for all agents

        Args:
            period: "daily", "weekly", "monthly", or "all"

        Returns:
            Dict mapping agent_id to statistics
        """
        start_time = self._get_period_start(period)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                agent_id,
                COUNT(*) as calls,
                SUM(input_tokens) as total_input,
                SUM(output_tokens) as total_output,
                SUM(total_tokens) as total_tokens,
                SUM(cost_usd) as total_cost
            FROM token_usage
        """

        params = []

        if start_time:
            query += " WHERE timestamp >= ?"
            params.append(start_time.isoformat())

        query += " GROUP BY agent_id ORDER BY total_cost DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()

        result = {}
        for row in rows:
            agent_id, calls, inp, out, tot, cost = row

            result[agent_id] = {
                "agent_id": agent_id,
                "total_calls": calls,
                "total_input_tokens": inp or 0,
                "total_output_tokens": out or 0,
                "total_tokens": tot or 0,
                "total_cost_usd": round(cost or 0.0, 4),
                "avg_tokens_per_call": round((tot or 0) / calls, 2) if calls > 0 else 0,
                "avg_cost_per_call": round((cost or 0.0) / calls, 4) if calls > 0 else 0
            }

        conn.close()

        return result

    def get_recent_calls(
        self,
        agent_id: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        Get recent token usage records

        Args:
            agent_id: Optional agent filter
            limit: Max records to return

        Returns:
            List of recent usage records
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                agent_id,
                timestamp,
                input_tokens,
                output_tokens,
                total_tokens,
                model,
                cost_usd,
                context
            FROM token_usage
        """

        params = []

        if agent_id:
            query += " WHERE agent_id = ?"
            params.append(agent_id)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()

        result = []
        for row in rows:
            result.append({
                "agent_id": row[0],
                "timestamp": row[1],
                "input_tokens": row[2],
                "output_tokens": row[3],
                "total_tokens": row[4],
                "model": row[5],
                "cost_usd": round(row[6], 4),
                "context": row[7]
            })

        conn.close()

        return result

    def get_cost_trend(
        self,
        agent_id: Optional[str] = None,
        days: int = 7
    ) -> List[Dict]:
        """
        Get daily cost trend

        Args:
            agent_id: Optional agent filter
            days: Number of days to include

        Returns:
            List of daily cost summaries
        """
        start_time = datetime.now() - timedelta(days=days)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                DATE(timestamp) as date,
                COUNT(*) as calls,
                SUM(total_tokens) as total_tokens,
                SUM(cost_usd) as total_cost
            FROM token_usage
            WHERE timestamp >= ?
        """

        params = [start_time.isoformat()]

        if agent_id:
            query += " AND agent_id = ?"
            params.append(agent_id)

        query += " GROUP BY DATE(timestamp) ORDER BY date DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()

        result = []
        for row in rows:
            result.append({
                "date": row[0],
                "calls": row[1],
                "total_tokens": row[2] or 0,
                "total_cost_usd": round(row[3] or 0.0, 4)
            })

        conn.close()

        return result

    def _calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model: str
    ) -> float:
        """Calculate cost in USD for token usage"""
        pricing = MODEL_PRICING.get(model)

        if not pricing:
            if self.strict:
                raise ValueError(
                    f"Unknown model {model!r}. Add it to MODEL_PRICING or "
                    "construct TokenTracker(strict=False) to fall back to "
                    "Sonnet pricing."
                )
            logger.warning(
                "token_tracker_unknown_model",
                extra={"model": model, "using_default_pricing": True}
            )
            pricing = MODEL_PRICING["claude-3-5-sonnet-20241022"]

        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]

        return input_cost + output_cost

    def _get_period_start(self, period: str) -> Optional[datetime]:
        """Get start datetime for period"""
        now = datetime.now()

        if period == "daily":
            return now - timedelta(days=1)
        elif period == "weekly":
            return now - timedelta(weeks=1)
        elif period == "monthly":
            return now - timedelta(days=30)
        elif period == "all":
            return None
        else:
            logger.warning(
                "token_tracker_unknown_period",
                extra={"period": period, "defaulting_to": "daily"}
            )
            return now - timedelta(days=1)


# Global tracker instance
_global_tracker: Optional[TokenTracker] = None


def get_token_tracker() -> TokenTracker:
    """Get global token tracker singleton"""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = TokenTracker()
    return _global_tracker
