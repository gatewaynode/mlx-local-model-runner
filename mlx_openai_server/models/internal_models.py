"""
Internal data models for the MLX OpenAI API server.

This module contains internal data structures used for model management,
configuration, and internal state tracking.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum


class ModelStatus(Enum):
    """Status of a model in the system."""
    LOADED = "loaded"
    LOADING = "loading"
    UNLOADED = "unloaded"
    ERROR = "error"


@dataclass
class ModelMetadata:
    """Metadata for a model."""
    name: str
    path: str
    model_type: str
    parameters: int
    context_length: int
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: Optional[datetime] = None
    load_count: int = 0
    total_inference_time: float = 0.0
    total_tokens_processed: int = 0


@dataclass
class ModelInstance:
    """A loaded model instance."""
    name: str
    model: Any  # MLX model object
    tokenizer: Any  # MLX tokenizer object
    metadata: ModelMetadata
    loaded_at: datetime = field(default_factory=datetime.now)
    memory_usage_mb: Optional[float] = None
    status: ModelStatus = ModelStatus.LOADED


@dataclass
class ModelConfig:
    """Configuration for model loading and management."""
    models_directory: str = "~/models"
    max_models_in_memory: int = 3
    model_cache_timeout_minutes: int = 30
    enable_memory_monitoring: bool = True
    enable_token_tracking: bool = True
    default_model: Optional[str] = "Mistral-7B-Instruct-v0.3-4bit"
    
    # MLX-specific configuration
    mlx_device: str = "auto"  # "cpu", "gpu", or "auto"
    mlx_dtype: str = "float16"  # "float16", "float32"
    mlx_quantization: Optional[str] = None  # "4bit", "8bit", etc.


@dataclass
class MemoryUsage:
    """Memory usage information for a model."""
    model_name: str
    memory_mb: float
    timestamp: datetime = field(default_factory=datetime.now)
    memory_type: str = "gpu"  # "gpu", "cpu", "unified"


@dataclass
class TokenUsage:
    """Token usage information for a request."""
    request_id: str
    model_name: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    timestamp: datetime = field(default_factory=datetime.now)
    duration_seconds: float = 0.0


@dataclass
class ModelLoadResult:
    """Result of a model loading operation."""
    success: bool
    model_name: str
    model_instance: Optional[ModelInstance] = None
    error_message: Optional[str] = None
    load_time_seconds: float = 0.0
    memory_usage_mb: Optional[float] = None


@dataclass
class ModelUnloadResult:
    """Result of a model unloading operation."""
    success: bool
    model_name: str
    error_message: Optional[str] = None
    memory_freed_mb: Optional[float] = None
    unload_time_seconds: float = 0.0


@dataclass
class SystemStats:
    """System-wide statistics."""
    total_models_loaded: int = 0
    total_memory_usage_mb: float = 0.0
    total_requests_processed: int = 0
    total_tokens_processed: int = 0
    average_response_time_seconds: float = 0.0
    uptime_seconds: float = 0.0
    last_updated: datetime = field(default_factory=datetime.now)


@dataclass
class ModelSearchCriteria:
    """Criteria for searching/filtering models."""
    name_pattern: Optional[str] = None
    model_type: Optional[str] = None
    min_parameters: Optional[int] = None
    max_parameters: Optional[int] = None
    status: Optional[ModelStatus] = None
    include_metadata: bool = True


@dataclass
class ModelValidationResult:
    """Result of model validation."""
    is_valid: bool
    model_name: str
    validation_errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Optional[ModelMetadata] = None 