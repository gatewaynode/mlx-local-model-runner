"""
Core model management functionality for the MLX OpenAI API server.

This module handles loading, unloading, and managing MLX models with
memory tracking, caching, and error handling.
"""

import os
import time
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta

import mlx.core as mx
from mlx_lm import load, generate

from ..models.internal_models import (
    ModelConfig, ModelInstance, ModelMetadata, ModelStatus,
    ModelLoadResult, ModelUnloadResult, MemoryUsage, ModelValidationResult
)
from ..utils.config import config_manager
from ..utils.security import security_guard
from .model_cache import model_cache


logger = logging.getLogger(__name__)


class ModelManagerError(Exception):
    """Base exception for model manager errors."""
    pass


class ModelNotFoundError(ModelManagerError):
    """Raised when a model is not found."""
    pass


class ModelLoadError(ModelManagerError):
    """Raised when a model fails to load."""
    pass


class ModelValidationError(ModelManagerError):
    """Raised when a model fails validation."""
    pass


class ModelManager:
    """
    Manages loading, unloading, and caching of MLX models.
    
    This class provides a thread-safe interface for managing models with
    automatic memory management, caching, and monitoring.
    """
    
    def __init__(self, config: Optional[ModelConfig] = None):
        """
        Initialize the model manager.
        
        Args:
            config: Model configuration. If None, loads from global config.
        """
        self.config = config or config_manager.get_model_config()
        self.models_directory = os.path.expanduser(self.config.models_directory)
        self.max_models_in_memory = self.config.max_models_in_memory
        
        # Thread-safe storage
        self._lock = threading.RLock()
        self._loaded_models: Dict[str, ModelInstance] = {}
        self._model_metadata: Dict[str, ModelMetadata] = {}
        self._access_times: Dict[str, datetime] = {}
        
        # Memory monitoring
        self._memory_usage: Dict[str, float] = {}
        self._total_memory_usage = 0.0
        
        # Statistics
        self._load_count = 0
        self._unload_count = 0
        self._total_load_time = 0.0
        self._total_unload_time = 0.0
        
        # Initialize MLX device
        self._setup_mlx_device()
        
        # Load initial metadata
        self._load_model_metadata()
        
        logger.info(f"ModelManager initialized with models directory: {self.models_directory}")
        logger.info(f"Max models in memory: {self.max_models_in_memory}")
    
    def _setup_mlx_device(self) -> None:
        """Setup MLX device configuration."""
        device = self.config.mlx_device
        if device == "auto":
            # Let MLX choose the best device
            logger.info("Using auto device selection for MLX")
        elif device == "gpu":
            # Force GPU usage
            mx.set_default_device(mx.gpu)
            logger.info("Forcing GPU usage for MLX")
        elif device == "cpu":
            # Force CPU usage
            mx.set_default_device(mx.cpu)
            logger.info("Forcing CPU usage for MLX")
        else:
            logger.warning(f"Unknown MLX device: {device}, using auto")
    
    def _load_model_metadata(self) -> None:
        """Load metadata for all available models."""
        if not os.path.exists(self.models_directory):
            logger.warning(f"Models directory does not exist: {self.models_directory}")
            return
        
        try:
            for item in os.listdir(self.models_directory):
                item_path = os.path.join(self.models_directory, item)
                if os.path.isdir(item_path):
                    # Try to load metadata from config.json or similar
                    metadata = self._extract_model_metadata(item, item_path)
                    if metadata:
                        self._model_metadata[item] = metadata
                        logger.debug(f"Loaded metadata for model: {item}")
        except Exception as e:
            logger.error(f"Error loading model metadata: {e}")
    
    def _extract_model_metadata(self, model_name: str, model_path: str) -> Optional[ModelMetadata]:
        """Extract metadata from a model directory."""
        try:
            # Look for common metadata files
            config_files = ["config.json", "model_config.json", "config.yaml"]
            config_path = None
            
            for config_file in config_files:
                potential_path = os.path.join(model_path, config_file)
                if os.path.exists(potential_path):
                    config_path = potential_path
                    break
            
            if not config_path:
                # Create basic metadata from directory name
                return ModelMetadata(
                    name=model_name,
                    path=model_path,
                    model_type="unknown",
                    parameters=0,  # Will be updated when model is loaded
                    context_length=4096  # Default
                )
            
            # Load metadata from config file
            import json
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            
            # Try different parameter field names
            parameters = (
                config_data.get("num_parameters") or
                config_data.get("parameters") or
                config_data.get("model_size") or
                0
            )
            
            # If no parameters in config, try to estimate from sharded files
            if parameters == 0:
                sharded_files = [f for f in os.listdir(model_path) if f.startswith("model-") and f.endswith(".safetensors")]
                if sharded_files:
                    # Estimate parameters from file sizes (rough approximation)
                    total_size = 0
                    for file in sharded_files:
                        file_path = os.path.join(model_path, file)
                        total_size += os.path.getsize(file_path)
                    
                    # Rough estimate: 2 bytes per parameter for float16, 4 bytes for float32
                    # This is a very rough approximation
                    parameters = int(total_size / 2)  # Assuming float16
                    logger.info(f"Estimated {parameters:,} parameters for {model_name} from {len(sharded_files)} sharded files")
            
            return ModelMetadata(
                name=model_name,
                path=model_path,
                model_type=config_data.get("model_type", "unknown"),
                parameters=parameters,
                context_length=config_data.get("max_position_embeddings", 4096)
            )
            
        except Exception as e:
            logger.warning(f"Could not extract metadata for {model_name}: {e}")
            return None
    
    def list_available_models(self) -> List[str]:
        """
        List all available models in the models directory.
        
        Returns:
            List of model names that can be loaded.
        """
        if not os.path.exists(self.models_directory):
            return []
        
        try:
            models = []
            for item in os.listdir(self.models_directory):
                item_path = os.path.join(self.models_directory, item)
                if os.path.isdir(item_path):
                    # Check if it looks like a model directory
                    if self._is_valid_model_directory(item_path):
                        models.append(item)
            return sorted(models)
        except Exception as e:
            logger.error(f"Error listing available models: {e}")
            return []
    
    def _is_valid_model_directory(self, path: str) -> bool:
        """Check if a directory contains a valid model."""
        # Look for common model files
        model_files = ["model.safetensors", "pytorch_model.bin", "model.pt", "tokenizer.json"]
        for file in model_files:
            if os.path.exists(os.path.join(path, file)):
                return True
        return False
    
    def load_model(self, model_name: str) -> ModelLoadResult:
        """
        Load a model and return the result.
        
        Args:
            model_name: Name of the model to load.
            
        Returns:
            ModelLoadResult containing success status and model instance.
        """
        start_time = time.time()
        
        try:
            with self._lock:
                # Check if model is already loaded
                if model_name in self._loaded_models:
                    self._access_times[model_name] = datetime.now()
                    logger.debug(f"Model {model_name} already loaded, returning cached instance")
                    return ModelLoadResult(
                        success=True,
                        model_name=model_name,
                        model_instance=self._loaded_models[model_name],
                        load_time_seconds=0.0,
                        memory_usage_mb=self._memory_usage.get(model_name, 0.0)
                    )
                
                # Validate model exists
                if not self._model_exists(model_name):
                    return ModelLoadResult(
                        success=False,
                        model_name=model_name,
                        error_message=f"Model {model_name} not found in {self.models_directory}"
                    )
                
                # Security check: Analyze model directory for malicious files
                model_path = os.path.join(self.models_directory, model_name)
                security_results = security_guard.analyze_model_directory(model_path)
                
                # Check if any files are unsafe
                unsafe_files = [path for path, result in security_results.items() if not result.is_safe]
                if unsafe_files:
                    unsafe_files_str = ", ".join(unsafe_files)
                    return ModelLoadResult(
                        success=False,
                        model_name=model_name,
                        error_message=f"Security check failed: Unsafe files detected: {unsafe_files_str}"
                    )
                
                logger.info(f"Security check passed for model {model_name}")
                
                # Check if we need to unload a model to make space
                if len(self._loaded_models) >= self.max_models_in_memory:
                    self._evict_least_used_model()
                
                # Load the model
                logger.info(f"Loading model: {model_name}")
                model, tokenizer = self._load_model_from_disk(model_name)
                
                # Create model instance
                metadata = self._model_metadata.get(model_name)
                if not metadata:
                    metadata = self._create_default_metadata(model_name)
                
                # Update metadata
                metadata.load_count += 1
                metadata.last_accessed = datetime.now()
                
                # Measure memory usage
                memory_usage = self._measure_memory_usage()
                
                model_instance = ModelInstance(
                    name=model_name,
                    model=model,
                    tokenizer=tokenizer,
                    metadata=metadata,
                    memory_usage_mb=memory_usage
                )
                
                # Store the model
                self._loaded_models[model_name] = model_instance
                self._access_times[model_name] = datetime.now()
                self._memory_usage[model_name] = memory_usage
                self._total_memory_usage += memory_usage
                
                # Add to cache
                model_cache.put_model(model_name, model_instance)
                
                # Update statistics
                self._load_count += 1
                load_time = time.time() - start_time
                self._total_load_time += load_time
                
                logger.info(f"Successfully loaded model {model_name} in {load_time:.2f}s")
                
                return ModelLoadResult(
                    success=True,
                    model_name=model_name,
                    model_instance=model_instance,
                    load_time_seconds=load_time,
                    memory_usage_mb=memory_usage
                )
                
        except Exception as e:
            load_time = time.time() - start_time
            logger.error(f"Failed to load model {model_name}: {e}")
            return ModelLoadResult(
                success=False,
                model_name=model_name,
                error_message=str(e),
                load_time_seconds=load_time
            )
    
    def _model_exists(self, model_name: str) -> bool:
        """Check if a model exists in the models directory."""
        model_path = os.path.join(self.models_directory, model_name)
        return os.path.exists(model_path) and os.path.isdir(model_path)
    
    def _load_model_from_disk(self, model_name: str) -> Tuple[Any, Any]:
        """Load model and tokenizer from disk using MLX-LM."""
        model_path = os.path.join(self.models_directory, model_name)
        
        try:
            # Use MLX-LM's load function
            model, tokenizer = load(model_path)
            return model, tokenizer
        except Exception as e:
            raise ModelLoadError(f"Failed to load model from {model_path}: {e}")
    
    def _create_default_metadata(self, model_name: str) -> ModelMetadata:
        """Create default metadata for a model."""
        model_path = os.path.join(self.models_directory, model_name)
        return ModelMetadata(
            name=model_name,
            path=model_path,
            model_type="unknown",
            parameters=0,
            context_length=4096
        )
    
    def _measure_memory_usage(self) -> float:
        """Measure current memory usage in MB."""
        try:
            # Get MLX memory usage
            if hasattr(mx, 'get_memory_info'):
                memory_info = mx.get_memory_info()
                return memory_info.get('total', 0) / (1024 * 1024)  # Convert to MB
            else:
                # Fallback to system memory
                import psutil
                process = psutil.Process()
                return process.memory_info().rss / (1024 * 1024)  # Convert to MB
        except Exception as e:
            logger.warning(f"Could not measure memory usage: {e}")
            return 0.0
    
    def _evict_least_used_model(self) -> None:
        """Evict the least recently used model to free memory."""
        if not self._access_times:
            return
        
        # Find least recently used model
        lru_model = min(self._access_times.items(), key=lambda x: x[1])[0]
        
        logger.info(f"Evicting least recently used model: {lru_model}")
        self.unload_model(lru_model)
    
    def unload_model(self, model_name: str) -> ModelUnloadResult:
        """
        Unload a model to free memory.
        
        Args:
            model_name: Name of the model to unload.
            
        Returns:
            ModelUnloadResult containing success status and memory freed.
        """
        start_time = time.time()
        
        try:
            with self._lock:
                if model_name not in self._loaded_models:
                    return ModelUnloadResult(
                        success=False,
                        model_name=model_name,
                        error_message=f"Model {model_name} is not loaded"
                    )
                
                # Get memory usage before unloading
                memory_freed = self._memory_usage.get(model_name, 0.0)
                
                # Remove from storage
                del self._loaded_models[model_name]
                if model_name in self._access_times:
                    del self._access_times[model_name]
                if model_name in self._memory_usage:
                    del self._memory_usage[model_name]
                
                # Update total memory usage
                self._total_memory_usage -= memory_freed
                
                # Remove from cache
                model_cache.remove_model(model_name)
                
                # Update statistics
                self._unload_count += 1
                unload_time = time.time() - start_time
                self._total_unload_time += unload_time
                
                logger.info(f"Successfully unloaded model {model_name}")
                
                return ModelUnloadResult(
                    success=True,
                    model_name=model_name,
                    memory_freed_mb=memory_freed,
                    unload_time_seconds=unload_time
                )
                
        except Exception as e:
            unload_time = time.time() - start_time
            logger.error(f"Failed to unload model {model_name}: {e}")
            return ModelUnloadResult(
                success=False,
                model_name=model_name,
                error_message=str(e),
                unload_time_seconds=unload_time
            )
    
    def get_model(self, model_name: str) -> Optional[ModelInstance]:
        """
        Get a loaded model instance.
        
        Args:
            model_name: Name of the model.
            
        Returns:
            ModelInstance if loaded, None otherwise.
        """
        with self._lock:
            if model_name in self._loaded_models:
                self._access_times[model_name] = datetime.now()
                # Also update cache access time
                cached_model = model_cache.get_model(model_name)
                return self._loaded_models[model_name]
            return None
    
    def is_model_loaded(self, model_name: str) -> bool:
        """Check if a model is currently loaded."""
        with self._lock:
            return model_name in self._loaded_models
    
    def get_loaded_models(self) -> List[str]:
        """Get list of currently loaded models."""
        with self._lock:
            return list(self._loaded_models.keys())
    
    def get_model_metadata(self, model_name: str) -> Optional[ModelMetadata]:
        """Get metadata for a model."""
        with self._lock:
            return self._model_metadata.get(model_name)
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get memory usage for all loaded models."""
        with self._lock:
            return self._memory_usage.copy()
    
    def get_total_memory_usage(self) -> float:
        """Get total memory usage in MB."""
        with self._lock:
            return self._total_memory_usage
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get model manager statistics."""
        with self._lock:
            return {
                "loaded_models_count": len(self._loaded_models),
                "total_models_available": len(self._model_metadata),
                "total_memory_usage_mb": self._total_memory_usage,
                "load_count": self._load_count,
                "unload_count": self._unload_count,
                "average_load_time": self._total_load_time / max(self._load_count, 1),
                "average_unload_time": self._total_unload_time / max(self._unload_count, 1),
                "max_models_in_memory": self.max_models_in_memory
            }
    
    def validate_model(self, model_name: str) -> ModelValidationResult:
        """
        Validate a model without loading it.
        
        Args:
            model_name: Name of the model to validate.
            
        Returns:
            ModelValidationResult containing validation status.
        """
        errors = []
        warnings = []
        
        # Check if model exists
        if not self._model_exists(model_name):
            errors.append(f"Model {model_name} not found in {self.models_directory}")
            return ModelValidationResult(
                is_valid=False,
                model_name=model_name,
                validation_errors=errors
            )
        
        model_path = os.path.join(self.models_directory, model_name)
        
        # Check for required files
        required_files = ["tokenizer.json", "tokenizer_config.json"]
        for file in required_files:
            if not os.path.exists(os.path.join(model_path, file)):
                warnings.append(f"Missing {file}")
        
        # Check for model files (support both single file and sharded formats)
        model_files = ["model.safetensors", "pytorch_model.bin", "model.pt"]
        has_model_file = any(os.path.exists(os.path.join(model_path, f)) for f in model_files)
        
        # Check for sharded model format (model-*.safetensors + model.safetensors.index.json)
        if not has_model_file:
            sharded_files = [f for f in os.listdir(model_path) if f.startswith("model-") and f.endswith(".safetensors")]
            index_file = os.path.join(model_path, "model.safetensors.index.json")
            has_sharded_model = len(sharded_files) > 0 and os.path.exists(index_file)
            if not has_sharded_model:
                errors.append("No model weights file found")
            else:
                warnings.append(f"Found {len(sharded_files)} sharded model files")
        
        # Check directory permissions
        if not os.access(model_path, os.R_OK):
            errors.append("No read permission for model directory")
        
        metadata = self._model_metadata.get(model_name)
        
        return ModelValidationResult(
            is_valid=len(errors) == 0,
            model_name=model_name,
            validation_errors=errors,
            warnings=warnings,
            metadata=metadata
        )
    
    def cleanup(self) -> None:
        """Cleanup resources and unload all models."""
        logger.info("Cleaning up ModelManager")
        with self._lock:
            for model_name in list(self._loaded_models.keys()):
                self.unload_model(model_name)
        # Clear cache
        model_cache.clear_cache()
        logger.info("ModelManager cleanup completed")


# Global model manager instance
model_manager = ModelManager() 