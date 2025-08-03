"""
Usage models for the MLX OpenAI API Server.

This module defines the data models for tracking token usage,
memory usage, and performance metrics.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum


class RequestStatus(Enum):
    """Status of an API request."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TokenUsage:
    """Token usage information for a request."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    def __post_init__(self):
        """Calculate total tokens if not provided."""
        if self.total_tokens == 0:
            self.total_tokens = self.prompt_tokens + self.completion_tokens


@dataclass
class MemoryUsage:
    """Memory usage information."""
    model_name: str
    memory_mb: float
    timestamp: datetime = field(default_factory=datetime.now)
    peak_memory_mb: Optional[float] = None
    memory_freed_mb: Optional[float] = None


@dataclass
class RequestMetrics:
    """Performance metrics for an API request."""
    request_id: str
    model_name: str
    endpoint: str
    status: RequestStatus
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = None
    token_usage: Optional[TokenUsage] = None
    memory_usage_mb: Optional[float] = None
    error_message: Optional[str] = None
    user_id: Optional[str] = None
    request_size_bytes: Optional[int] = None
    response_size_bytes: Optional[int] = None
    
    def __post_init__(self):
        """Calculate duration if end_time is provided."""
        if self.end_time and not self.duration_ms:
            self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000


@dataclass
class ModelUsageStats:
    """Usage statistics for a specific model."""
    model_name: str
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_tokens_processed: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_duration_ms: float = 0.0
    average_duration_ms: float = 0.0
    peak_memory_usage_mb: float = 0.0
    current_memory_usage_mb: float = 0.0
    first_request_time: Optional[datetime] = None
    last_request_time: Optional[datetime] = None
    load_count: int = 0
    unload_count: int = 0
    total_load_time_ms: float = 0.0
    average_load_time_ms: float = 0.0
    
    def update_stats(self, metrics: RequestMetrics):
        """Update statistics with new request metrics."""
        self.total_requests += 1
        self.last_request_time = metrics.end_time or datetime.now()
        
        if not self.first_request_time:
            self.first_request_time = metrics.start_time
        
        if metrics.status == RequestStatus.COMPLETED:
            self.successful_requests += 1
        elif metrics.status == RequestStatus.FAILED:
            self.failed_requests += 1
        
        if metrics.duration_ms:
            self.total_duration_ms += metrics.duration_ms
            self.average_duration_ms = self.total_duration_ms / self.total_requests
        
        if metrics.token_usage:
            self.total_tokens_processed += metrics.token_usage.total_tokens
            self.total_prompt_tokens += metrics.token_usage.prompt_tokens
            self.total_completion_tokens += metrics.token_usage.completion_tokens
        
        if metrics.memory_usage_mb:
            self.current_memory_usage_mb = metrics.memory_usage_mb
            if metrics.memory_usage_mb > self.peak_memory_usage_mb:
                self.peak_memory_usage_mb = metrics.memory_usage_mb


@dataclass
class GlobalUsageStats:
    """Global usage statistics across all models."""
    total_requests: int = 0
    total_tokens_processed: int = 0
    total_memory_usage_mb: float = 0.0
    active_models: int = 0
    total_models_loaded: int = 0
    start_time: datetime = field(default_factory=datetime.now)
    last_request_time: Optional[datetime] = None
    average_response_time_ms: float = 0.0
    requests_per_minute: float = 0.0
    error_rate: float = 0.0
    
    def calculate_metrics(self, model_stats: List[ModelUsageStats]):
        """Calculate global metrics from model statistics."""
        self.total_requests = sum(stat.total_requests for stat in model_stats)
        self.total_tokens_processed = sum(stat.total_tokens_processed for stat in model_stats)
        self.total_memory_usage_mb = sum(stat.current_memory_usage_mb for stat in model_stats)
        self.active_models = len([stat for stat in model_stats if stat.current_memory_usage_mb > 0])
        self.total_models_loaded = sum(stat.load_count for stat in model_stats)
        
        if model_stats:
            latest_request = max((stat.last_request_time for stat in model_stats if stat.last_request_time), default=None)
            if latest_request:
                self.last_request_time = latest_request
        
        # Calculate average response time
        total_duration = sum(stat.total_duration_ms for stat in model_stats)
        if self.total_requests > 0:
            self.average_response_time_ms = total_duration / self.total_requests
        
        # Calculate requests per minute
        if self.start_time and self.last_request_time:
            total_minutes = (self.last_request_time - self.start_time).total_seconds() / 60
            if total_minutes > 0:
                self.requests_per_minute = self.total_requests / total_minutes
        
        # Calculate error rate
        total_failed = sum(stat.failed_requests for stat in model_stats)
        if self.total_requests > 0:
            self.error_rate = total_failed / self.total_requests


@dataclass
class UsageReport:
    """Comprehensive usage report."""
    timestamp: datetime = field(default_factory=datetime.now)
    global_stats: GlobalUsageStats = field(default_factory=GlobalUsageStats)
    model_stats: Dict[str, ModelUsageStats] = field(default_factory=dict)
    recent_requests: List[RequestMetrics] = field(default_factory=list)
    memory_history: List[MemoryUsage] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "global_stats": {
                "total_requests": self.global_stats.total_requests,
                "total_tokens_processed": self.global_stats.total_tokens_processed,
                "total_memory_usage_mb": self.global_stats.total_memory_usage_mb,
                "active_models": self.global_stats.active_models,
                "average_response_time_ms": self.global_stats.average_response_time_ms,
                "requests_per_minute": self.global_stats.requests_per_minute,
                "error_rate": self.global_stats.error_rate
            },
            "model_stats": {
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
                for model_name, stats in self.model_stats.items()
            },
            "recent_requests_count": len(self.recent_requests),
            "memory_history_count": len(self.memory_history)
        } 