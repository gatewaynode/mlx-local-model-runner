"""
Token tracking for the MLX OpenAI API Server.

This module provides accurate token counting and usage tracking
for API requests.
"""

import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import threading
from collections import defaultdict, deque

from ..models.usage_models import (
    TokenUsage, RequestMetrics, ModelUsageStats, 
    GlobalUsageStats, RequestStatus
)

logger = logging.getLogger(__name__)


class TokenTracker:
    """
    Tracks token usage across all API requests.
    
    This class provides accurate token counting and maintains
    comprehensive usage statistics for monitoring and billing.
    """
    
    def __init__(self, max_history_size: int = 1000):
        """
        Initialize the token tracker.
        
        Args:
            max_history_size: Maximum number of recent requests to keep in history
        """
        self.max_history_size = max_history_size
        self._lock = threading.Lock()
        
        # Request tracking
        self._active_requests: Dict[str, RequestMetrics] = {}
        self._request_history: deque = deque(maxlen=max_history_size)
        
        # Model statistics
        self._model_stats: Dict[str, ModelUsageStats] = defaultdict(
            lambda: ModelUsageStats(model_name="")
        )
        
        # Global statistics
        self._global_stats = GlobalUsageStats()
        
        # Token counting cache for efficiency
        self._token_cache: Dict[str, int] = {}
        self._cache_ttl = timedelta(hours=1)
        self._cache_timestamps: Dict[str, datetime] = {}
    
    def start_request(self, request_id: str, model_name: str, endpoint: str, 
                     user_id: Optional[str] = None) -> None:
        """
        Start tracking a new request.
        
        Args:
            request_id: Unique identifier for the request
            model_name: Name of the model being used
            endpoint: API endpoint being called
            user_id: Optional user identifier
        """
        with self._lock:
            metrics = RequestMetrics(
                request_id=request_id,
                model_name=model_name,
                endpoint=endpoint,
                status=RequestStatus.PENDING,
                start_time=datetime.now(),
                user_id=user_id
            )
            
            self._active_requests[request_id] = metrics
            
            # Initialize model stats if needed
            if model_name not in self._model_stats:
                self._model_stats[model_name] = ModelUsageStats(model_name=model_name)
            
            logger.debug(f"Started tracking request {request_id} for model {model_name}")
    
    def update_request_status(self, request_id: str, status: RequestStatus, 
                            error_message: Optional[str] = None) -> None:
        """
        Update the status of an active request.
        
        Args:
            request_id: Unique identifier for the request
            status: New status for the request
            error_message: Error message if request failed
        """
        with self._lock:
            if request_id in self._active_requests:
                metrics = self._active_requests[request_id]
                metrics.status = status
                if error_message:
                    metrics.error_message = error_message
                
                logger.debug(f"Updated request {request_id} status to {status}")
    
    def complete_request(self, request_id: str, token_usage: Optional[TokenUsage] = None,
                        memory_usage_mb: Optional[float] = None,
                        request_size_bytes: Optional[int] = None,
                        response_size_bytes: Optional[int] = None) -> None:
        """
        Complete tracking for a request.
        
        Args:
            request_id: Unique identifier for the request
            token_usage: Token usage information
            memory_usage_mb: Memory usage in MB
            request_size_bytes: Size of the request in bytes
            response_size_bytes: Size of the response in bytes
        """
        with self._lock:
            if request_id not in self._active_requests:
                logger.warning(f"Attempted to complete unknown request {request_id}")
                return
            
            metrics = self._active_requests[request_id]
            metrics.end_time = datetime.now()
            metrics.status = RequestStatus.COMPLETED
            metrics.token_usage = token_usage
            metrics.memory_usage_mb = memory_usage_mb
            metrics.request_size_bytes = request_size_bytes
            metrics.response_size_bytes = response_size_bytes
            
            # Move to history
            self._request_history.append(metrics)
            del self._active_requests[request_id]
            
            # Update model statistics
            model_stats = self._model_stats[metrics.model_name]
            model_stats.update_stats(metrics)
            
            # Update global statistics
            self._update_global_stats()
            
            logger.debug(f"Completed tracking request {request_id}")
    
    def fail_request(self, request_id: str, error_message: str) -> None:
        """
        Mark a request as failed.
        
        Args:
            request_id: Unique identifier for the request
            error_message: Error message describing the failure
        """
        with self._lock:
            if request_id not in self._active_requests:
                logger.warning(f"Attempted to fail unknown request {request_id}")
                return
            
            metrics = self._active_requests[request_id]
            metrics.end_time = datetime.now()
            metrics.status = RequestStatus.FAILED
            metrics.error_message = error_message
            
            # Move to history
            self._request_history.append(metrics)
            del self._active_requests[request_id]
            
            # Update model statistics
            model_stats = self._model_stats[metrics.model_name]
            model_stats.update_stats(metrics)
            
            # Update global statistics
            self._update_global_stats()
            
            logger.debug(f"Failed request {request_id}: {error_message}")
    
    def count_tokens(self, text: str, model_name: str) -> int:
        """
        Count tokens in text for a specific model.
        
        This is a simplified token counting implementation.
        In a production environment, you would use the actual
        tokenizer for each model.
        
        Args:
            text: Text to count tokens in
            model_name: Name of the model (for caching)
            
        Returns:
            Estimated number of tokens
        """
        # Create cache key
        cache_key = f"{model_name}:{hash(text)}"
        
        # Check cache
        if cache_key in self._token_cache:
            timestamp = self._cache_timestamps.get(cache_key)
            if timestamp and datetime.now() - timestamp < self._cache_ttl:
                return self._token_cache[cache_key]
        
        # Simple token counting (words + punctuation)
        # This is a rough approximation - real implementation would use tokenizer
        tokens = len(text.split()) + len([c for c in text if c in '.,!?;:'])
        
        # Cache result
        self._token_cache[cache_key] = tokens
        self._cache_timestamps[cache_key] = datetime.now()
        
        return tokens
    
    def get_model_stats(self, model_name: Optional[str] = None) -> Dict:
        """
        Get usage statistics for models.
        
        Args:
            model_name: Specific model name, or None for all models
            
        Returns:
            Dictionary containing usage statistics
        """
        with self._lock:
            if model_name:
                if model_name in self._model_stats:
                    stats = self._model_stats[model_name]
                    return {
                        "model_name": stats.model_name,
                        "total_requests": stats.total_requests,
                        "successful_requests": stats.successful_requests,
                        "failed_requests": stats.failed_requests,
                        "total_tokens_processed": stats.total_tokens_processed,
                        "total_prompt_tokens": stats.total_prompt_tokens,
                        "total_completion_tokens": stats.total_completion_tokens,
                        "average_duration_ms": stats.average_duration_ms,
                        "current_memory_usage_mb": stats.current_memory_usage_mb,
                        "peak_memory_usage_mb": stats.peak_memory_usage_mb,
                        "load_count": stats.load_count,
                        "unload_count": stats.unload_count,
                        "average_load_time_ms": stats.average_load_time_ms,
                        "first_request_time": stats.first_request_time.isoformat() if stats.first_request_time else None,
                        "last_request_time": stats.last_request_time.isoformat() if stats.last_request_time else None
                    }
                else:
                    return {}
            else:
                return {
                    model_name: {
                        "total_requests": stats.total_requests,
                        "successful_requests": stats.successful_requests,
                        "failed_requests": stats.failed_requests,
                        "total_tokens_processed": stats.total_tokens_processed,
                        "average_duration_ms": stats.average_duration_ms,
                        "current_memory_usage_mb": stats.current_memory_usage_mb,
                        "peak_memory_usage_mb": stats.peak_memory_usage_mb,
                        "load_count": stats.load_count,
                        "average_load_time_ms": stats.average_load_time_ms
                    }
                    for model_name, stats in self._model_stats.items()
                }
    
    def get_global_stats(self) -> Dict:
        """
        Get global usage statistics.
        
        Returns:
            Dictionary containing global statistics
        """
        with self._lock:
            return {
                "total_requests": self._global_stats.total_requests,
                "total_tokens_processed": self._global_stats.total_tokens_processed,
                "total_memory_usage_mb": self._global_stats.total_memory_usage_mb,
                "active_models": self._global_stats.active_models,
                "total_models_loaded": self._global_stats.total_models_loaded,
                "average_response_time_ms": self._global_stats.average_response_time_ms,
                "requests_per_minute": self._global_stats.requests_per_minute,
                "error_rate": self._global_stats.error_rate,
                "start_time": self._global_stats.start_time.isoformat(),
                "last_request_time": self._global_stats.last_request_time.isoformat() if self._global_stats.last_request_time else None,
                "active_requests": len(self._active_requests)
            }
    
    def get_recent_requests(self, limit: int = 100) -> List[Dict]:
        """
        Get recent request history.
        
        Args:
            limit: Maximum number of requests to return
            
        Returns:
            List of recent request metrics
        """
        with self._lock:
            recent = list(self._request_history)[-limit:]
            return [
                {
                    "request_id": req.request_id,
                    "model_name": req.model_name,
                    "endpoint": req.endpoint,
                    "status": req.status.value,
                    "start_time": req.start_time.isoformat(),
                    "end_time": req.end_time.isoformat() if req.end_time else None,
                    "duration_ms": req.duration_ms,
                    "token_usage": {
                        "prompt_tokens": req.token_usage.prompt_tokens,
                        "completion_tokens": req.token_usage.completion_tokens,
                        "total_tokens": req.token_usage.total_tokens
                    } if req.token_usage else None,
                    "memory_usage_mb": req.memory_usage_mb,
                    "error_message": req.error_message,
                    "user_id": req.user_id
                }
                for req in recent
            ]
    
    def track_model_load(self, model_name: str, load_time_ms: float) -> None:
        """
        Track model loading statistics.
        
        Args:
            model_name: Name of the model
            load_time_ms: Time taken to load the model in milliseconds
        """
        with self._lock:
            if model_name not in self._model_stats:
                self._model_stats[model_name] = ModelUsageStats(model_name=model_name)
            
            stats = self._model_stats[model_name]
            stats.load_count += 1
            stats.total_load_time_ms += load_time_ms
            stats.average_load_time_ms = stats.total_load_time_ms / stats.load_count
            
            logger.debug(f"Tracked model load for {model_name}: {load_time_ms:.2f}ms")
    
    def track_model_unload(self, model_name: str) -> None:
        """
        Track model unloading statistics.
        
        Args:
            model_name: Name of the model
        """
        with self._lock:
            if model_name in self._model_stats:
                stats = self._model_stats[model_name]
                stats.unload_count += 1
                stats.current_memory_usage_mb = 0.0
                
                logger.debug(f"Tracked model unload for {model_name}")
    
    def _update_global_stats(self) -> None:
        """Update global statistics from model statistics."""
        model_stats_list = list(self._model_stats.values())
        self._global_stats.calculate_metrics(model_stats_list)
    
    def clear_history(self) -> None:
        """Clear request history and reset statistics."""
        with self._lock:
            self._request_history.clear()
            self._active_requests.clear()
            self._model_stats.clear()
            self._global_stats = GlobalUsageStats()
            self._token_cache.clear()
            self._cache_timestamps.clear()
            
            logger.info("Cleared all token tracking history and statistics")


# Global token tracker instance
token_tracker = TokenTracker() 