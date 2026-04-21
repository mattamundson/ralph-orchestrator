"""
Agent Observability Metrics for Health Monitoring

Provides dashboard-ready metrics for agent health:
- Per-agent success/failure rate
- Average response time
- Token consumption trends
- Agent interaction graph (who calls whom)
- Health scoring and alerting

Based on "Agents 201" production patterns.
"""

import logging
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple


logger = logging.getLogger(__name__)


@dataclass
class AgentCall:
    """Record of a single agent call"""
    agent_id: str
    timestamp: datetime
    success: bool
    duration_ms: float
    tokens: Optional[int] = None
    error_type: Optional[str] = None
    called_by: Optional[str] = None  # Which agent called this agent (for interaction graph)


class AgentMetrics:
    """
    Agent Observability Metrics

    Tracks and aggregates agent performance metrics:
    - Call counts (success/failure)
    - Response times
    - Token usage
    - Error patterns
    - Agent interaction chains

    Usage:
        metrics = AgentMetrics()

        # Record agent call
        start = time.time()
        try:
            result = await agent.execute()
            duration_ms = (time.time() - start) * 1000
            metrics.record_call(
                agent_id="inventory_agent",
                success=True,
                duration_ms=duration_ms,
                tokens=result.get("tokens", 0)
            )
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            metrics.record_call(
                agent_id="inventory_agent",
                success=False,
                duration_ms=duration_ms,
                error_type=type(e).__name__
            )

        # Query metrics
        health = metrics.get_agent_health("inventory_agent")
        all_health = metrics.get_all_health()
        interactions = metrics.get_interaction_graph()
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize metrics tracker

        Args:
            db_path: Path to SQLite database (default: ./database/metrics.db)
        """
        if db_path is None:
            db_dir = Path(__file__).parent.parent / "database"
            db_dir.mkdir(exist_ok=True)
            db_path = str(db_dir / "metrics.db")

        self.db_path = db_path
        self._init_database()

        logger.info(
            "agent_metrics_initialized",
            extra={"db_path": self.db_path}
        )

    def _init_database(self):
        """Initialize database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Agent call records
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                success BOOLEAN NOT NULL,
                duration_ms REAL NOT NULL,
                tokens INTEGER,
                error_type TEXT,
                called_by TEXT
            )
        """)

        # Create indexes for fast queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_calls_agent_time
            ON agent_calls(agent_id, timestamp DESC)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_calls_timestamp
            ON agent_calls(timestamp DESC)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_calls_success
            ON agent_calls(agent_id, success)
        """)

        # Agent interaction edges (for graph)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                from_agent TEXT NOT NULL,
                to_agent TEXT NOT NULL,
                call_count INTEGER DEFAULT 1,
                last_called DATETIME NOT NULL,
                avg_duration_ms REAL
            )
        """)

        cursor.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_interaction_pair
            ON agent_interactions(from_agent, to_agent)
        """)

        conn.commit()
        conn.close()

        logger.info("agent_metrics_database_initialized")

    def record_call(
        self,
        agent_id: str,
        success: bool,
        duration_ms: float,
        tokens: Optional[int] = None,
        error_type: Optional[str] = None,
        called_by: Optional[str] = None
    ):
        """
        Record an agent call

        Args:
            agent_id: Agent identifier
            success: Whether call succeeded
            duration_ms: Call duration in milliseconds
            tokens: Optional token count
            error_type: Optional error type if failed
            called_by: Optional calling agent ID
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        timestamp = datetime.now()

        # Record call
        cursor.execute("""
            INSERT INTO agent_calls
            (agent_id, timestamp, success, duration_ms, tokens, error_type, called_by)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            agent_id,
            timestamp.isoformat(),
            success,
            duration_ms,
            tokens,
            error_type,
            called_by
        ))

        # Update interaction graph if called_by is provided
        if called_by:
            cursor.execute("""
                INSERT INTO agent_interactions
                (from_agent, to_agent, call_count, last_called, avg_duration_ms)
                VALUES (?, ?, 1, ?, ?)
                ON CONFLICT(from_agent, to_agent) DO UPDATE SET
                    call_count = call_count + 1,
                    last_called = excluded.last_called,
                    avg_duration_ms = (avg_duration_ms * call_count + excluded.avg_duration_ms) / (call_count + 1)
            """, (
                called_by,
                agent_id,
                timestamp.isoformat(),
                duration_ms
            ))

        conn.commit()
        conn.close()

        logger.debug(
            "agent_call_recorded",
            extra={
                "agent_id": agent_id,
                "success": success,
                "duration_ms": duration_ms,
                "tokens": tokens,
                "called_by": called_by
            }
        )

    def get_agent_health(
        self,
        agent_id: str,
        period: str = "daily"
    ) -> Dict:
        """
        Get health metrics for a specific agent

        Args:
            agent_id: Agent identifier
            period: "hourly", "daily", "weekly", or "all"

        Returns:
            Dict with health metrics including score (0-100)
        """
        start_time = self._get_period_start(period)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                COUNT(*) as total_calls,
                SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as successful_calls,
                AVG(duration_ms) as avg_duration,
                MIN(duration_ms) as min_duration,
                MAX(duration_ms) as max_duration,
                SUM(tokens) as total_tokens
            FROM agent_calls
            WHERE agent_id = ?
        """

        params = [agent_id]

        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time.isoformat())

        cursor.execute(query, params)
        row = cursor.fetchone()

        total_calls = row[0] or 0
        successful_calls = row[1] or 0
        avg_duration = row[2] or 0
        min_duration = row[3] or 0
        max_duration = row[4] or 0
        total_tokens = row[5] or 0

        # Calculate success rate
        success_rate = (successful_calls / total_calls * 100) if total_calls > 0 else 0

        # Get recent errors
        cursor.execute("""
            SELECT error_type, COUNT(*) as count
            FROM agent_calls
            WHERE agent_id = ? AND success = 0 AND error_type IS NOT NULL
            GROUP BY error_type
            ORDER BY count DESC
            LIMIT 5
        """, [agent_id])

        error_types = {row[0]: row[1] for row in cursor.fetchall()}

        # Get recent trend (last 10 calls)
        cursor.execute("""
            SELECT success, timestamp
            FROM agent_calls
            WHERE agent_id = ?
            ORDER BY timestamp DESC
            LIMIT 10
        """, [agent_id])

        recent_calls = [{"success": bool(row[0]), "timestamp": row[1]} for row in cursor.fetchall()]

        conn.close()

        # Calculate health score (0-100)
        health_score = self._calculate_health_score(
            success_rate=success_rate,
            avg_duration=avg_duration,
            total_calls=total_calls,
            recent_calls=recent_calls
        )

        return {
            "agent_id": agent_id,
            "period": period,
            "health_score": health_score,
            "status": self._get_health_status(health_score),
            "total_calls": total_calls,
            "successful_calls": successful_calls,
            "failed_calls": total_calls - successful_calls,
            "success_rate": round(success_rate, 2),
            "avg_duration_ms": round(avg_duration, 2),
            "min_duration_ms": round(min_duration, 2),
            "max_duration_ms": round(max_duration, 2),
            "total_tokens": total_tokens,
            "error_types": error_types,
            "recent_calls": recent_calls
        }

    def get_all_health(self, period: str = "daily") -> Dict[str, Dict]:
        """
        Get health metrics for all agents

        Args:
            period: "hourly", "daily", "weekly", or "all"

        Returns:
            Dict mapping agent_id to health metrics
        """
        start_time = self._get_period_start(period)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                agent_id,
                COUNT(*) as total_calls,
                SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as successful_calls,
                AVG(duration_ms) as avg_duration
            FROM agent_calls
        """

        params = []

        if start_time:
            query += " WHERE timestamp >= ?"
            params.append(start_time.isoformat())

        query += " GROUP BY agent_id ORDER BY total_calls DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()

        conn.close()

        result = {}
        for row in rows:
            agent_id = row[0]
            total_calls = row[1]
            successful_calls = row[2] or 0
            avg_duration = row[3] or 0

            success_rate = (successful_calls / total_calls * 100) if total_calls > 0 else 0

            health_score = self._calculate_health_score(
                success_rate=success_rate,
                avg_duration=avg_duration,
                total_calls=total_calls,
                recent_calls=[]
            )

            result[agent_id] = {
                "agent_id": agent_id,
                "health_score": health_score,
                "status": self._get_health_status(health_score),
                "total_calls": total_calls,
                "success_rate": round(success_rate, 2),
                "avg_duration_ms": round(avg_duration, 2)
            }

        return result

    def get_interaction_graph(self) -> Dict:
        """
        Get agent interaction graph

        Returns:
            Dict with nodes (agents) and edges (interactions)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get all unique agents
        cursor.execute("""
            SELECT DISTINCT agent_id
            FROM agent_calls
        """)

        nodes = [{"id": row[0], "label": row[0]} for row in cursor.fetchall()]

        # Get interactions
        cursor.execute("""
            SELECT
                from_agent,
                to_agent,
                call_count,
                avg_duration_ms,
                last_called
            FROM agent_interactions
            ORDER BY call_count DESC
        """)

        edges = []
        for row in cursor.fetchall():
            edges.append({
                "from": row[0],
                "to": row[1],
                "calls": row[2],
                "avg_duration_ms": round(row[3], 2) if row[3] else 0,
                "last_called": row[4]
            })

        conn.close()

        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": len(nodes),
            "total_edges": len(edges)
        }

    def get_performance_trend(
        self,
        agent_id: Optional[str] = None,
        days: int = 7
    ) -> List[Dict]:
        """
        Get daily performance trend

        Args:
            agent_id: Optional agent filter
            days: Number of days to include

        Returns:
            List of daily performance summaries
        """
        start_time = datetime.now() - timedelta(days=days)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                DATE(timestamp) as date,
                COUNT(*) as calls,
                SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as successes,
                AVG(duration_ms) as avg_duration
            FROM agent_calls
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
            calls = row[1]
            successes = row[2] or 0
            success_rate = (successes / calls * 100) if calls > 0 else 0

            result.append({
                "date": row[0],
                "calls": calls,
                "successes": successes,
                "success_rate": round(success_rate, 2),
                "avg_duration_ms": round(row[3] or 0, 2)
            })

        conn.close()

        return result

    def get_error_analysis(
        self,
        agent_id: Optional[str] = None,
        period: str = "daily"
    ) -> Dict:
        """
        Get error analysis

        Args:
            agent_id: Optional agent filter
            period: "hourly", "daily", "weekly", or "all"

        Returns:
            Dict with error statistics
        """
        start_time = self._get_period_start(period)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT
                error_type,
                COUNT(*) as count,
                AVG(duration_ms) as avg_duration
            FROM agent_calls
            WHERE success = 0 AND error_type IS NOT NULL
        """

        params = []

        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time.isoformat())

        if agent_id:
            query += " AND agent_id = ?"
            params.append(agent_id)

        query += " GROUP BY error_type ORDER BY count DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()

        errors_by_type = {}
        total_errors = 0

        for row in rows:
            error_type = row[0]
            count = row[1]
            avg_duration = row[2] or 0

            errors_by_type[error_type] = {
                "count": count,
                "avg_duration_ms": round(avg_duration, 2)
            }
            total_errors += count

        conn.close()

        return {
            "total_errors": total_errors,
            "unique_error_types": len(errors_by_type),
            "errors_by_type": errors_by_type,
            "period": period
        }

    def _calculate_health_score(
        self,
        success_rate: float,
        avg_duration: float,
        total_calls: int,
        recent_calls: List[Dict]
    ) -> int:
        """
        Calculate health score (0-100)

        Factors:
        - Success rate (60% weight)
        - Recent trend (20% weight)
        - Response time (10% weight)
        - Call volume (10% weight)
        """
        score = 0

        # Success rate component (60 points)
        score += success_rate * 0.6

        # Recent trend component (20 points)
        if len(recent_calls) >= 5:
            recent_successes = sum(1 for call in recent_calls[:5] if call["success"])
            recent_rate = (recent_successes / 5) * 100
            score += recent_rate * 0.2

        # Response time component (10 points)
        # Penalize if average duration > 5 seconds (5000ms)
        if avg_duration > 0:
            time_score = max(0, 100 - (avg_duration / 50))  # Normalize to 0-100
            score += time_score * 0.1

        # Call volume component (10 points)
        # Bonus for healthy call volume (1+ per period)
        volume_score = min(100, total_calls * 10)  # Max out at 10 calls
        score += volume_score * 0.1

        return int(min(100, max(0, score)))

    def _get_health_status(self, health_score: int) -> str:
        """Convert health score to status"""
        if health_score >= 90:
            return "excellent"
        elif health_score >= 75:
            return "good"
        elif health_score >= 60:
            return "fair"
        elif health_score >= 40:
            return "poor"
        else:
            return "critical"

    def _get_period_start(self, period: str) -> Optional[datetime]:
        """Get start datetime for period"""
        now = datetime.now()

        if period == "hourly":
            return now - timedelta(hours=1)
        elif period == "daily":
            return now - timedelta(days=1)
        elif period == "weekly":
            return now - timedelta(weeks=1)
        elif period == "monthly":
            return now - timedelta(days=30)
        elif period == "all":
            return None
        else:
            logger.warning(
                "agent_metrics_unknown_period",
                extra={"period": period, "defaulting_to": "daily"}
            )
            return now - timedelta(days=1)


# Global metrics instance
_global_metrics: Optional[AgentMetrics] = None


def get_agent_metrics() -> AgentMetrics:
    """Get global agent metrics singleton"""
    global _global_metrics
    if _global_metrics is None:
        _global_metrics = AgentMetrics()
    return _global_metrics
