from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class FastMemoryEngine:
    """GLiNER-based dynamic NLP extraction engine."""

    def __init__(self) -> None:
        import sys
        import os
        import json
        from pathlib import Path
        
        system = os.getenv("MEMORY_EXTRACTION_SYSTEM", "gliner").strip().lower()
        use_gliner_env = os.getenv("USE_GLINER", "").strip().lower()
        
        if system == "legacy" or use_gliner_env in ("false", "0", "no", "off"):
            logger.info("GLiNER engine loading skipped (switched to legacy system via environment variable).")
            self.model = None
            return

        # Load gliner_config.json
        config_path = Path(__file__).resolve().parents[2] / "config" / "gliner_config.json"
        if not config_path.exists():
            config_path = Path("config/gliner_config.json")
            
        # Default fallback parameters
        self.model_name = "urchade/gliner_small-v2.1"
        self.load_onnx_quantized = True
        self.score_threshold = 0.40
        self.labels = [
            "user_name",
            "user_occupation",
            "user_school",
            "preference_topic",
            "preference_value",
            "goal_task",
            "goal_deadline",
            "procedure_step"
        ]
        
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config_data = json.load(f)
                self.model_name = config_data.get("model_name", self.model_name)
                self.load_onnx_quantized = config_data.get("load_onnx_quantized", self.load_onnx_quantized)
                self.score_threshold = config_data.get("score_threshold", self.score_threshold)
                self.labels = config_data.get("labels", self.labels)
                logger.info("Loaded GLiNER configuration from %s", config_path)
            except Exception as e:
                logger.warning("Failed to load gliner_config.json, using defaults: %s", e)

        if "pytest" in sys.modules:
            self.model = None
            return
            
        try:
            from gliner import GLiNER
            # Load quantized or standard model as configured
            try:
                if self.load_onnx_quantized:
                    self.model = GLiNER.from_pretrained(self.model_name, load_onnx_quantized=True)
                    logger.info("Loaded GLiNER with load_onnx_quantized=True successfully")
                else:
                    self.model = GLiNER.from_pretrained(self.model_name)
                    logger.info("Loaded GLiNER successfully")
            except TypeError:
                try:
                    # Fallback to standard ONNX loading if signature doesn't match
                    self.model = GLiNER.from_pretrained(self.model_name, load_onnx_model=True, load_tokenizer=True)
                    logger.info("Loaded GLiNER with load_onnx_model=True successfully")
                except Exception:
                    # Fallback to standard loading
                    self.model = GLiNER.from_pretrained(self.model_name)
                    logger.info("Loaded GLiNER standard successfully")
        except Exception as e:
            logger.error("Failed to load GLiNER model %s: %s", self.model_name, e)
            self.model = None

    def process(self, text: str) -> list[dict[str, Any]]:
        if not self.model:
            return []
        try:
            predictions = self.model.predict_entities(text, self.labels)
            results = []
            for pred in predictions:
                if isinstance(pred, dict):
                    text_val = pred.get("text", "")
                    label_val = pred.get("label", "")
                    score = float(pred.get("score", 0.0))
                else:
                    text_val = getattr(pred, "text", "")
                    label_val = getattr(pred, "label", "")
                    score = float(getattr(pred, "score", 0.0))
                
                # Filter by score_threshold
                if score >= self.score_threshold:
                    results.append({
                        "text": text_val,
                        "label": label_val,
                        "score": score
                    })
            return results
        except Exception as e:
            logger.error("GLiNER predict_entities prediction failed: %s", e)
            return []
