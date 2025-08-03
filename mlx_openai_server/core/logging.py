"""
Logging system for the MLX OpenAI API Server.

This module provides comprehensive logging functionality for
API requests, model operations, and system events.
"""

import logging
import json
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List
from pathlib import Path
import threading
from collections import deque
from collections import defaultdict

from ..models.usage_models import RequestMetrics, RequestStatus, TokenUsage

logger = logging.getLogger(__name__)


class APILogger:
    """
    Comprehensive logging system for API operations.
    
    This class provides structured logging for all API requests,
    model operations, and system events with correlation IDs
    and performance metrics.
    """
    
    def __init__(self, log_file: Optional[str] = None, max_log_size: int = 1000):
        """
        Initialize the API logger.
        
        Args:
            log_file: Optional file path for logging
            max_log_size: Maximum number of log entries to keep in memory
        """
        self.log_file = log_file
        self.max_log_size = max_log_size
        self._lock = threading.Lock()
        
        # In-memory log storage
        self._log_entries: deque = deque(maxlen=max_log_size)
        
        # Request correlation
        self._request_logs: Dict[str, List[Dict]] = defaultdict(list)
        
        # Setup file logging if specified
        if log_file:
            self._setup_file_logging()
    
    def _setup_file_logging(self) -> None:
        """Setup file logging."""
        try:
            log_path = Path(self.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Create file handler
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.INFO)
            
            # Create formatter
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(formatter)
            
            # Add handler to root logger
            logging.getLogger().addHandler(file_handler)
            
            logger.info(f"File logging enabled: {self.log_file}")
            
        except Exception as e:
            logger.error(f"Failed to setup file logging: {e}")
    
    def log_request_start(self, request_id: str, model_name: str, endpoint: str,
                         user_id: Optional[str] = None, request_data: Optional[Dict] = None) -> None:
        """
        Log the start of an API request.
        
        Args:
            request_id: Unique request identifier
            model_name: Name of the model being used
            endpoint: API endpoint being called
            user_id: Optional user identifier
            request_data: Optional request data (will be sanitized)
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO",
            "request_id": request_id,
            "event": "request_start",
            "model_name": model_name,
            "endpoint": endpoint,
            "user_id": user_id,
            "request_size_bytes": len(json.dumps(request_data)) if request_data else 0
        }
        
        self._add_log_entry(log_entry)
        logger.info(f"Request started: {request_id} - {endpoint} - {model_name}")
    
    def log_request_processing(self, request_id: str, status: str = "processing") -> None:
        """
        Log request processing status.
        
        Args:
            request_id: Unique request identifier
            status: Processing status
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO",
            "request_id": request_id,
            "event": "request_processing",
            "status": status
        }
        
        self._add_log_entry(log_entry)
        logger.info(f"Request processing: {request_id} - {status}")
    
    def log_request_complete(self, request_id: str, token_usage: Optional[TokenUsage] = None,
                           memory_usage_mb: Optional[float] = None,
                           response_size_bytes: Optional[int] = None,
                           duration_ms: Optional[float] = None) -> None:
        """
        Log the completion of an API request.
        
        Args:
            request_id: Unique request identifier
            token_usage: Token usage information
            memory_usage_mb: Memory usage in MB
            response_size_bytes: Size of response in bytes
            duration_ms: Request duration in milliseconds
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO",
            "request_id": request_id,
            "event": "request_complete",
            "token_usage": {
                "prompt_tokens": token_usage.prompt_tokens,
                "completion_tokens": token_usage.completion_tokens,
                "total_tokens": token_usage.total_tokens
            } if token_usage else None,
            "memory_usage_mb": memory_usage_mb,
            "response_size_bytes": response_size_bytes,
            "duration_ms": duration_ms
        }
        
        self._add_log_entry(log_entry)
        logger.info(f"Request completed: {request_id} - {duration_ms:.2f}ms - {token_usage.total_tokens if token_usage else 0} tokens")
    
    def log_request_error(self, request_id: str, error_message: str, 
                         error_type: str = "api_error") -> None:
        """
        Log an API request error.
        
        Args:
            request_id: Unique request identifier
            error_message: Error message
            error_type: Type of error
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "ERROR",
            "request_id": request_id,
            "event": "request_error",
            "error_message": error_message,
            "error_type": error_type
        }
        
        self._add_log_entry(log_entry)
        logger.error(f"Request error: {request_id} - {error_type} - {error_message}")
    
    def log_model_load(self, model_name: str, load_time_ms: float, 
                      memory_usage_mb: float, success: bool = True) -> None:
        """
        Log model loading operation.
        
        Args:
            model_name: Name of the model
            load_time_ms: Time taken to load in milliseconds
            memory_usage_mb: Memory usage after loading
            success: Whether loading was successful
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO" if success else "ERROR",
            "event": "model_load",
            "model_name": model_name,
            "load_time_ms": load_time_ms,
            "memory_usage_mb": memory_usage_mb,
            "success": success
        }
        
        self._add_log_entry(log_entry)
        
        if success:
            logger.info(f"Model loaded: {model_name} - {load_time_ms:.2f}ms - {memory_usage_mb:.2f}MB")
        else:
            logger.error(f"Model load failed: {model_name}")
    
    def log_model_unload(self, model_name: str, unload_time_ms: float,
                        memory_freed_mb: float, success: bool = True) -> None:
        """
        Log model unloading operation.
        
        Args:
            model_name: Name of the model
            unload_time_ms: Time taken to unload in milliseconds
            memory_freed_mb: Memory freed in MB
            success: Whether unloading was successful
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO" if success else "ERROR",
            "event": "model_unload",
            "model_name": model_name,
            "unload_time_ms": unload_time_ms,
            "memory_freed_mb": memory_freed_mb,
            "success": success
        }
        
        self._add_log_entry(log_entry)
        
        if success:
            logger.info(f"Model unloaded: {model_name} - {unload_time_ms:.2f}ms - {memory_freed_mb:.2f}MB freed")
        else:
            logger.error(f"Model unload failed: {model_name}")
    
    def log_memory_alert(self, model_name: str, current_memory_mb: float,
                        threshold_mb: float) -> None:
        """
        Log memory usage alert.
        
        Args:
            model_name: Name of the model
            current_memory_mb: Current memory usage in MB
            threshold_mb: Memory threshold in MB
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "WARNING",
            "event": "memory_alert",
            "model_name": model_name,
            "current_memory_mb": current_memory_mb,
            "threshold_mb": threshold_mb,
            "excess_mb": current_memory_mb - threshold_mb
        }
        
        self._add_log_entry(log_entry)
        logger.warning(f"Memory alert: {model_name} - {current_memory_mb:.2f}MB (threshold: {threshold_mb:.2f}MB)")
    
    def log_system_event(self, event_type: str, message: str, 
                        data: Optional[Dict] = None) -> None:
        """
        Log system-level events.
        
        Args:
            event_type: Type of system event
            message: Event message
            data: Optional event data
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO",
            "event": "system_event",
            "event_type": event_type,
            "message": message,
            "data": data
        }
        
        self._add_log_entry(log_entry)
        logger.info(f"System event: {event_type} - {message}")
    
    def log_performance_metric(self, metric_name: str, value: float, 
                              unit: str = "", tags: Optional[Dict] = None) -> None:
        """
        Log performance metrics.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            unit: Unit of measurement
            tags: Optional tags for the metric
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": "INFO",
            "event": "performance_metric",
            "metric_name": metric_name,
            "value": value,
            "unit": unit,
            "tags": tags or {}
        }
        
        self._add_log_entry(log_entry)
        logger.info(f"Performance metric: {metric_name} = {value}{unit}")
    
    def _add_log_entry(self, log_entry: Dict[str, Any]) -> None:
        """Add a log entry to the in-memory storage."""
        with self._lock:
            self._log_entries.append(log_entry)
            
            # Add to request-specific logs if request_id is present
            if "request_id" in log_entry:
                self._request_logs[log_entry["request_id"]].append(log_entry)
    
    def get_request_logs(self, request_id: str) -> List[Dict[str, Any]]:
        """
        Get all logs for a specific request.
        
        Args:
            request_id: Unique request identifier
            
        Returns:
            List of log entries for the request
        """
        with self._lock:
            return self._request_logs.get(request_id, [])
    
    def get_recent_logs(self, limit: int = 100, level: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get recent log entries.
        
        Args:
            limit: Maximum number of entries to return
            level: Filter by log level (INFO, ERROR, WARNING, etc.)
            
        Returns:
            List of recent log entries
        """
        with self._lock:
            logs = list(self._log_entries)
            
            if level:
                logs = [log for log in logs if log.get("level") == level]
            
            return logs[-limit:]
    
    def get_logs_by_event(self, event_type: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get logs filtered by event type.
        
        Args:
            event_type: Type of event to filter by
            limit: Maximum number of entries to return
            
        Returns:
            List of log entries for the event type
        """
        with self._lock:
            logs = [log for log in self._log_entries if log.get("event") == event_type]
            return logs[-limit:]
    
    def get_log_summary(self, hours: int = 24) -> Dict[str, Any]:
        """
        Get a summary of logs for the specified time period.
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            Dictionary containing log summary
        """
        cutoff_time = datetime.now().timestamp() - (hours * 3600)
        
        with self._lock:
            recent_logs = [
                log for log in self._log_entries
                if datetime.fromisoformat(log["timestamp"]).timestamp() >= cutoff_time
            ]
            
            # Count by level
            level_counts = {}
            event_counts = {}
            
            for log in recent_logs:
                level = log.get("level", "UNKNOWN")
                event = log.get("event", "UNKNOWN")
                
                level_counts[level] = level_counts.get(level, 0) + 1
                event_counts[event] = event_counts.get(event, 0) + 1
            
            return {
                "total_logs": len(recent_logs),
                "level_counts": level_counts,
                "event_counts": event_counts,
                "time_period_hours": hours
            }
    
    def clear_logs(self) -> None:
        """Clear all stored logs."""
        with self._lock:
            self._log_entries.clear()
            self._request_logs.clear()
            logger.info("Cleared all stored logs")
    
    def export_logs(self, file_path: str, format: str = "json") -> None:
        """
        Export logs to a file.
        
        Args:
            file_path: Path to export file
            format: Export format (json, csv)
        """
        try:
            with self._lock:
                logs = list(self._log_entries)
            
            if format.lower() == "json":
                with open(file_path, 'w') as f:
                    json.dump(logs, f, indent=2)
            elif format.lower() == "csv":
                import csv
                with open(file_path, 'w', newline='') as f:
                    if logs:
                        writer = csv.DictWriter(f, fieldnames=logs[0].keys())
                        writer.writeheader()
                        writer.writerows(logs)
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            logger.info(f"Exported {len(logs)} logs to {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to export logs: {e}")


# Global API logger instance
api_logger = APILogger() 