"""
FastAPI Endpoints for Orchestration Improvements

Provides REST API endpoints for:
- Token usage statistics
- Agent health metrics
- Circuit breaker status
- Memory management stats

To integrate into a FastAPI app:
    from ralph_orchestrator.fastapi_router import create_orchestration_router
    app.include_router(create_orchestration_router())
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Optional, Sequence
import logging

from ralph_orchestrator.token_tracker import get_token_tracker
from ralph_orchestrator.agent_metrics import get_agent_metrics as get_metrics_service
from ralph_orchestrator.circuit_breaker import get_circuit_breaker_registry
from ralph_orchestrator.agent_memory import get_memory_manager, get_window_memory


logger = logging.getLogger(__name__)


def create_orchestration_router(
    dependencies: Optional[Sequence] = None,
) -> APIRouter:
    """
    Create FastAPI router with orchestration endpoints.

    These endpoints expose token-cost data, agent metrics, circuit-breaker
    state, and memory stats. **They are unauthenticated by default.** If the
    router is mounted on a public-facing app, pass FastAPI dependencies that
    enforce authentication.

    Args:
        dependencies: FastAPI dependencies (typically `Depends(...)` calls)
            applied to every endpoint. Use this to enforce API-key, JWT, or
            session-based auth. If omitted, a warning is logged at router
            creation time and the endpoints are open.

    Usage:
        # Public dashboard, no auth (development only):
        app.include_router(create_orchestration_router())

        # With API-key auth:
        from fastapi import Depends, Header, HTTPException, status

        async def verify_api_key(x_api_key: str = Header(...)):
            if x_api_key != settings.ORCHESTRATOR_API_KEY:
                raise HTTPException(status.HTTP_401_UNAUTHORIZED)

        app.include_router(
            create_orchestration_router(dependencies=[Depends(verify_api_key)])
        )
    """
    if not dependencies:
        logger.warning(
            "orchestration_router_unauthenticated",
            extra={
                "message": (
                    "create_orchestration_router() called without auth "
                    "dependencies. /api/agents/* endpoints are open. Pass "
                    "dependencies=[Depends(your_auth)] before deploying "
                    "to a public-facing host."
                )
            },
        )

    router = APIRouter(
        prefix="/api/agents",
        tags=["Agent Orchestration"],
        dependencies=list(dependencies) if dependencies else None,
    )

    @router.get("/token-stats")
    async def get_token_stats(
        agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
        period: str = Query("daily", description="Period: hourly, daily, weekly, monthly, all")
    ):
        """
        Get token usage statistics

        Returns detailed token consumption by agent with cost estimates.

        **Period Options:**
        - hourly: Last hour
        - daily: Last 24 hours (default)
        - weekly: Last 7 days
        - monthly: Last 30 days
        - all: All time
        """
        try:
            tracker = get_token_tracker()

            if agent_id:
                stats = {agent_id: tracker.get_agent_stats(agent_id, period)}
            else:
                stats = tracker.get_all_stats(period)

            return {
                "status": "success",
                "period": period,
                "agent_count": len(stats),
                "data": stats
            }

        except Exception as e:
            logger.error(f"Token stats error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/token-stats/recent")
    async def get_recent_token_calls(
        agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
        limit: int = Query(100, description="Max records to return", ge=1, le=1000)
    ):
        """Get recent token usage records"""
        try:
            tracker = get_token_tracker()
            recent = tracker.get_recent_calls(agent_id, limit)

            return {
                "status": "success",
                "count": len(recent),
                "data": recent
            }

        except Exception as e:
            logger.error(f"Recent token calls error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/token-stats/trend")
    async def get_token_trend(
        agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
        days: int = Query(7, description="Number of days", ge=1, le=90)
    ):
        """Get daily token cost trend"""
        try:
            tracker = get_token_tracker()
            trend = tracker.get_cost_trend(agent_id, days)

            return {
                "status": "success",
                "days": days,
                "data": trend
            }

        except Exception as e:
            logger.error(f"Token trend error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/metrics")
    async def get_agent_metrics(
        agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
        period: str = Query("daily", description="Period: hourly, daily, weekly, all")
    ):
        """
        Get agent performance metrics

        Returns health scores, success rates, response times, and error analysis.

        **Health Score (0-100):**
        - 90-100: Excellent
        - 75-89: Good
        - 60-74: Fair
        - 40-59: Poor
        - 0-39: Critical
        """
        try:
            metrics = get_metrics_service()

            if agent_id:
                health = metrics.get_agent_health(agent_id, period)
                data = {agent_id: health}
            else:
                data = metrics.get_all_health(period)

            return {
                "status": "success",
                "period": period,
                "agent_count": len(data),
                "data": data
            }

        except Exception as e:
            logger.error(f"Agent metrics error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/metrics/trend")
    async def get_metrics_trend(
        agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
        days: int = Query(7, description="Number of days", ge=1, le=90)
    ):
        """Get daily performance trend"""
        try:
            metrics = get_metrics_service()
            trend = metrics.get_performance_trend(agent_id, days)

            return {
                "status": "success",
                "days": days,
                "data": trend
            }

        except Exception as e:
            logger.error(f"Metrics trend error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/metrics/errors")
    async def get_error_analysis(
        agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
        period: str = Query("daily", description="Period: hourly, daily, weekly, all")
    ):
        """Get error analysis"""
        try:
            metrics = get_metrics_service()
            errors = metrics.get_error_analysis(agent_id, period)

            return {
                "status": "success",
                "data": errors
            }

        except Exception as e:
            logger.error(f"Error analysis error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/metrics/interactions")
    async def get_interaction_graph():
        """
        Get agent interaction graph

        Returns nodes (agents) and edges (who calls whom) for visualization.
        Useful for understanding agent coordination patterns.
        """
        try:
            metrics = get_metrics_service()
            graph = metrics.get_interaction_graph()

            return {
                "status": "success",
                "data": graph
            }

        except Exception as e:
            logger.error(f"Interaction graph error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/health")
    async def get_agent_health_summary():
        """
        Quick health check for all agents

        Returns condensed health summary with circuit breaker status.
        """
        try:
            metrics = get_metrics_service()
            circuit_registry = get_circuit_breaker_registry()

            # Get health from metrics
            all_health = metrics.get_all_health("daily")

            # Get circuit breaker states
            circuit_states = circuit_registry.get_all_states()

            # Combine data
            summary = []
            for agent_id, health in all_health.items():
                circuit_state = circuit_states.get(agent_id, {})

                summary.append({
                    "agent_id": agent_id,
                    "health_score": health["health_score"],
                    "status": health["status"],
                    "success_rate": health["success_rate"],
                    "circuit_state": circuit_state.get("state", "unknown"),
                    "consecutive_failures": circuit_state.get("consecutive_failures", 0)
                })

            # Sort by health score (worst first)
            summary.sort(key=lambda x: x["health_score"])

            # Overall system health
            if summary:
                avg_health = sum(s["health_score"] for s in summary) / len(summary)
                open_circuits = len([s for s in summary if s["circuit_state"] == "open"])
                critical_agents = len([s for s in summary if s["health_score"] < 40])
            else:
                avg_health = 100
                open_circuits = 0
                critical_agents = 0

            return {
                "status": "success",
                "system_health": {
                    "average_health_score": round(avg_health, 2),
                    "open_circuits": open_circuits,
                    "critical_agents": critical_agents,
                    "total_agents": len(summary),
                    "overall_status": "healthy" if avg_health >= 75 else "degraded" if avg_health >= 50 else "unhealthy"
                },
                "agents": summary
            }

        except Exception as e:
            logger.error(f"Health summary error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/circuit-breakers")
    async def get_circuit_breaker_status():
        """
        Get circuit breaker status for all agents

        Shows which agents have open circuits and need recovery.
        """
        try:
            circuit_registry = get_circuit_breaker_registry()

            states = circuit_registry.get_all_states()
            open_circuits = circuit_registry.get_open_circuits()

            return {
                "status": "success",
                "total_breakers": len(states),
                "open_circuits": len(open_circuits),
                "open_circuit_ids": open_circuits,
                "data": states
            }

        except Exception as e:
            logger.error(f"Circuit breaker status error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/circuit-breakers/{agent_id}/reset")
    async def reset_circuit_breaker(agent_id: str):
        """
        Manually reset a circuit breaker

        Use this to force recovery after fixing underlying issues.
        """
        try:
            circuit_registry = get_circuit_breaker_registry()
            breaker = circuit_registry.get_breaker(agent_id)

            breaker.force_close()

            return {
                "status": "success",
                "message": f"Circuit breaker for {agent_id} has been reset",
                "state": breaker.get_state()
            }

        except Exception as e:
            logger.error(f"Circuit breaker reset error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/memory/stats")
    async def get_memory_stats():
        """
        Get memory management statistics

        Returns stats for session-based memory and window memory.
        """
        try:
            memory_manager = get_memory_manager()
            window_memory = get_window_memory()

            return {
                "status": "success",
                "session_memory": {
                    "active_sessions": len(memory_manager.active_sessions),
                    "shared_state_keys": len(memory_manager.shared_state)
                },
                "window_memory": window_memory.get_stats()
            }

        except Exception as e:
            logger.error(f"Memory stats error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/memory/window/context")
    async def get_window_context():
        """Get current window memory context"""
        try:
            window_memory = get_window_memory()
            context = window_memory.get_context()

            return {
                "status": "success",
                "message_count": len(context),
                "data": context
            }

        except Exception as e:
            logger.error(f"Window context error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/memory/window/clear")
    async def clear_window_memory():
        """Clear window memory (use with caution)"""
        try:
            window_memory = get_window_memory()
            window_memory.clear()

            return {
                "status": "success",
                "message": "Window memory cleared"
            }

        except Exception as e:
            logger.error(f"Window clear error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    return router
