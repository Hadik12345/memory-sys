from __future__ import annotations

import html
from typing import Any


class DiagnosticsDashboard:
    def __init__(self, manager: Any):
        self.manager = manager

    def snapshot(self) -> dict[str, Any]:
        stats = self.manager.get_statistics()
        metrics = stats.get("metrics", {})
        return {
            "memory_count": stats.get("memory_count", 0),
            "vector_count": stats.get("vector_count", 0),
            "storage_bytes": stats.get("storage_bytes", 0),
            "semantic_cache_entries": stats.get("semantic_cache_entries", 0),
            "writes": metrics.get("writes", 0),
            "reads": metrics.get("reads", 0),
            "embedding_cache_hits": metrics.get("embedding_cache_hits", 0),
            "embedding_cache_misses": metrics.get("embedding_cache_misses", 0),
            "consolidation_runs": metrics.get("consolidation_runs", 0),
            "decay_runs": metrics.get("decay_runs", 0),
            "by_type": stats.get("by_type", {}),
            "embedding": stats.get("embedding", {}),
        }

    def render_html(self) -> str:
        data = self.snapshot()
        rows = "\n".join(
            f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>"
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
    th {{ background: #eef2f5; width: 14rem; }}
  </style>
</head>
<body>
  <h1>Memory Diagnostics</h1>
  <table>{rows}</table>
</body>
</html>"""

