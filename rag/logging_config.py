"""
Structured logging configuration for the steel RAG chatbot.
"""

import logging
import sys
import time
import uuid
from datetime import datetime, timezone

# Third-party imports
try:
    from pythonjsonlogger import jsonlogger
    _HAS_JSON_LOGGER = True
except ImportError:
    _HAS_JSON_LOGGER = False


class StructuredFormatter(jsonlogger.JsonFormatter if _HAS_JSON_LOGGER else logging.Formatter):
    """Custom JSON formatter with structured fields."""

    def add_fields(self, record, log_formatted, message_dict):
        super().add_fields(record, log_formatted, message_dict)

        # Always present fields
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
        record["level"] = record.levelname
        record["logger"] = record.name
        record["message"] = record.getMessage()

        # Remove redundant fields added by parent
        for field in ["levelname", "name", "msg", "message"]:
            record.pop(field, None)

    def process_log_record(self, record):
        # Add request_id if present in record
        if hasattr(record, "request_id"):
            record.request_id = str(record.request_id)
        if hasattr(record, "latency_ms"):
            record.latency_ms = round(record.latency_ms, 2)
        return record


def setup_logging(level: str = "INFO", json_format: bool = True):
    """Configure logging for the application."""

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)

    if json_format and _HAS_JSON_LOGGER:
        formatter = StructuredFormatter(
            "%(timestamp)s %(level)s %(logger)s %(request_id)s %(message)s"
        )
    else:
        # Fallback to simple text format
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Reduce noise from third-party libraries
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    return root_logger


# Utility: add logger adapter for request context
class RequestContextAdapter(logging.LoggerAdapter):
    """Logger adapter that injects request_id and latency_ms into every log call."""

    def process(self, msg, kwargs):
        extra = kwargs.get("extra", {})
        extra["request_id"] = getattr(self, "request_id", "-")
        extra["latency_ms"] = getattr(self, "latency_ms", None)
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger_with_context(name: str, request_id: str = None, latency_ms: float = None):
    """
    Get a logger with request context pre-attached.
    Usage: logger = get_logger_with_context(__name__, request_id=req_id, latency_ms=latency)
           logger.info("some message")  # auto-includes request_id and latency_ms
    """
    adapter = RequestContextAdapter(logging.getLogger(name), {})
    if request_id:
        adapter.request_id = request_id
    if latency_ms is not None:
        adapter.latency_ms = latency_ms
    return adapter


def generate_request_id():
    """Generate a unique request ID."""
    return str(uuid.uuid4())[:8]


def log_latency(logger, operation: str, latency_ms: float, request_id: str = None, **kwargs):
    """Log an operation with latency in structured format."""
    extra = {"latency_ms": round(latency_ms, 2), "operation": operation}
    if request_id:
        extra["request_id"] = request_id
    extra.update(kwargs)
    logger.info(f"{operation} completed", extra=extra)
