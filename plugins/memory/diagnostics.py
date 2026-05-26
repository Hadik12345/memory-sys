from __future__ import annotations

import html
from typing import Any


class DiagnosticsDashboard:
    def __init__(self, manager: Any):
        self.manager = manager

    def snapshot(self) -> dict[str, Any]:
        stats = self.manager.get_statistics()
        metrics = stats.get("metrics", {})
        hot_path = stats.get("hot_path_latency", {})
        bg_jobs = stats.get("background_jobs", {})
        compression = stats.get("compression", {})
        workers = stats.get("agent_workers", {})
        return {
            # Core memory stats
            "memory_count": stats.get("memory_count", 0),
            "vector_count": stats.get("vector_count", 0),
            "storage_bytes": stats.get("storage_bytes", 0),
            "semantic_cache_entries": stats.get("semantic_cache_entries", 0),
            # Operation counters
            "writes": metrics.get("writes", 0),
            "reads": metrics.get("reads", 0),
            "embedding_cache_hits": metrics.get("embedding_cache_hits", 0),
            "embedding_cache_misses": metrics.get("embedding_cache_misses", 0),
            "consolidation_runs": metrics.get("consolidation_runs", 0),
            "decay_runs": metrics.get("decay_runs", 0),
            "by_type": stats.get("by_type", {}),
            "embedding": stats.get("embedding", {}),
            # Hot-path latency (p50/p95 per step)
            "hot_path_latency_exact_cache": hot_path.get("exact_cache", {}),
            "hot_path_latency_working_memory": hot_path.get("working_memory", {}),
            "hot_path_latency_embed": hot_path.get("embed", {}),
            "hot_path_latency_vector_search": hot_path.get("vector_search", {}),
            "hot_path_latency_pack_context": hot_path.get("pack_context", {}),
            "hot_path_latency_total": hot_path.get("total", {}),
            # Background job queue
            "bg_job_queue_depth": bg_jobs.get("queue_depth", {}),
            "bg_job_queue_by_priority": bg_jobs.get("queue_depth_by_priority", {}),
            "bg_job_enqueued": bg_jobs.get("enqueued", 0),
            "bg_job_completed": bg_jobs.get("completed", 0),
            "bg_job_failed": bg_jobs.get("failed", 0),
            "bg_job_latency_p50_ms": bg_jobs.get("latency_p50_ms", 0),
            "bg_job_latency_p95_ms": bg_jobs.get("latency_p95_ms", 0),
            # Session compression
            "compression_runs": compression.get("runs", 0),
            "compression_llm_calls": compression.get("llm_calls", 0),
            "compression_llm_usage_rate": compression.get("llm_usage_rate", 0.0),
            # Agent workers
            "agent_workers": workers,
            # Memory Pipeline (Jarvis NLP)
            "pipeline_messages_processed": stats.get("memory_pipeline", {}).get("messages_processed", 0),
            "pipeline_rule_hits": stats.get("memory_pipeline", {}).get("rule_hits", 0),
            "pipeline_qwen_calls": stats.get("memory_pipeline", {}).get("qwen_calls", 0),
            "pipeline_qwen_percentage": stats.get("memory_pipeline", {}).get("qwen_percentage", 0.0),
            "pipeline_avg_latency_ms": stats.get("memory_pipeline", {}).get("average_latency_ms", 0.0),
            "pipeline_duplicates_prevented": stats.get("memory_pipeline", {}).get("duplicates_prevented", 0),
            "pipeline_types": stats.get("memory_pipeline", {}).get("memory_type_distribution", {}),
        }

    def render_html(self) -> str:
        data = self.snapshot()

        def fmt(value: Any) -> str:
            if isinstance(value, dict):
                inner = ", ".join(f"{k}: {v}" for k, v in value.items())
                return f"{{{inner}}}"
            return html.escape(str(value))

        rows = "\n".join(
            f"<tr><th>{html.escape(str(key))}</th><td>{fmt(value)}</td></tr>"
            for key, value in data.items()
        )
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Memory Diagnostics</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #17202a; }}
    table {{ border-collapse: collapse; min-width: 36rem; }}
    th, td {{ border: 1px solid #ccd2d8; padding: .55rem .75rem; text-align: left; vertical-align: top; }}
    th {{ background: #eef2f5; width: 18rem; }}
    td {{ font-family: monospace; font-size: 0.9em; }}
    h2 {{ color: #2c3e50; margin-top: 1.5rem; border-bottom: 2px solid #eef2f5; padding-bottom: 0.3rem; }}
  </style>
</head>
<body>
  <h1>Memory Diagnostics</h1>
  <table>{rows}</table>
</body>
</html>"""
