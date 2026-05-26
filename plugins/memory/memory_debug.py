from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def trace_memory_pipeline(
    input_text: str,
    *,
    normalized: str = "",
    ignored: bool = False,
    memory_type: str = "",
    confidence: float = 0.0,
    quality: float = 0.0,
    duplicate: bool = False,
    action: str = "STORE",
) -> str:
    """Formats and returns a clean, trace table of the pipeline execution flow."""
    lines = [
        "================ MEMORY PIPELINE TRACE ================",
        f"INPUT      : {input_text}",
        f"NORMALIZED : {normalized}",
        f"IGNORE     : {ignored}",
        f"CLASS      : {memory_type}",
        f"CONF       : {confidence:.4f}",
        f"QUALITY    : {quality:.4f}",
        f"DUP        : {duplicate}",
        f"ACTION     : {action}",
        "=======================================================",
    ]
    trace_str = "\n".join(lines)
    logger.info(trace_str)
    return trace_str
