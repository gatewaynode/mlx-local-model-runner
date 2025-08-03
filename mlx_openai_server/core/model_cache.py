"""
Model caching for the MLX OpenAI API Server.

This module provides intelligent caching for loaded models with
LRU eviction and memory pressure handling.
"""

import logging
import time
import threading
from typing import Dict, Optional, Tuple, Any, List
from datetime import datetime, timedelta
from collections import OrderedDict

from ..models.internal_models import ModelInstance, ModelMetadata
from ..models.usage_models import MemoryUsage

logger = logging.getLogger(__name__)


class ModelCache:
    """
    Intelligent model caching with LRU eviction and memory management.
    
    This class provides efficient caching of loaded models with automatic
    eviction based on usage patterns and memory pressure.
    """
    
    def __init__(self, max_models: int = 3, max_memory_mb: float = 16000.0):
        """
        Initialize the model cache.
        
        Args:
            max_models: Maximum number of models to keep in cache
            max_memory_mb: Maximum memory usage in MB before eviction
        """
        self.max_models = max_models
        self.max_memory_mb = max_memory_mb
        self._lock = threading.RLock()
        
        # Cache storage using OrderedDict for LRU behavior
        self._cache: OrderedDict[str, ModelInstance] = OrderedDict()
        
        # Access tracking
        self._access_times: Dict[str, datetime] = {}
        self._access_counts: Dict[str, int] = {}
        
        # Memory tracking
        self._current_memory_mb = 0.0
        self._memory_usage: Dict[str, float] = {}
        
        # Statistics
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._loads = 0
    
    def get_model(self, model_name: str) -> Optional[ModelInstance]:
        """
        Get a model from cache.
        
        Args:
            model_name: Name of the model to retrieve
            
        Returns:
            ModelInstance if found in cache, None otherwise
        """
        with self._lock:
            if model_name in self._cache:
                # Update access tracking
                self._access_times[model_name] = datetime.now()
                self._access_counts[model_name] = self._access_counts.get(model_name, 0) + 1
                
                # Move to end (most recently used)
                self._cache.move_to_end(model_name)
                
                self._hits += 1
                logger.debug(f"Cache hit for model: {model_name}")
                return self._cache[model_name]
            
            self._misses += 1
            logger.debug(f"Cache miss for model: {model_name}")
            return None
    
    def put_model(self, model_name: str, model_instance: ModelInstance) -> bool:
        """
        Add a model to the cache.
        
        Args:
            model_name: Name of the model
            model_instance: Model instance to cache
            
        Returns:
            True if successfully cached, False if eviction failed
        """
        with self._lock:
            # Check if we need to evict models
            if not self._can_fit_model(model_name, model_instance.memory_usage_mb or 0.0):
                if not self._evict_models_for_new_model(model_name, model_instance.memory_usage_mb or 0.0):
                    logger.warning(f"Failed to evict models to make space for {model_name}")
                    return False
            
            # Add to cache
            self._cache[model_name] = model_instance
            self._access_times[model_name] = datetime.now()
            self._access_counts[model_name] = 1
            
            # Update memory tracking
            try:
                memory_usage = float(model_instance.memory_usage_mb or 0.0)
            except (TypeError, ValueError):
                memory_usage = 0.0
            self._memory_usage[model_name] = memory_usage
            self._current_memory_mb += memory_usage
            
            self._loads += 1
            logger.info(f"Cached model: {model_name} ({memory_usage:.2f} MB)")
            return True
    
    def remove_model(self, model_name: str) -> Optional[ModelInstance]:
        """
        Remove a model from cache.
        
        Args:
            model_name: Name of the model to remove
            
        Returns:
            Removed ModelInstance if found, None otherwise
        """
        with self._lock:
            if model_name in self._cache:
                model_instance = self._cache.pop(model_name)
                
                # Update memory tracking
                memory_usage = self._memory_usage.pop(model_name, 0.0)
                self._current_memory_mb -= memory_usage
                
                # Clean up tracking
                self._access_times.pop(model_name, None)
                self._access_counts.pop(model_name, None)
                
                logger.info(f"Removed model from cache: {model_name}")
                return model_instance
            
            return None
    
    def has_model(self, model_name: str) -> bool:
        """Check if a model is in the cache."""
        with self._lock:
            return model_name in self._cache
    
    def get_cached_models(self) -> List[str]:
        """Get list of cached model names."""
        with self._lock:
            return list(self._cache.keys())
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            total_requests = self._hits + self._misses
            hit_rate = self._hits / total_requests if total_requests > 0 else 0.0
            
            return {
                "max_models": self.max_models,
                "max_memory_mb": self.max_memory_mb,
                "current_models": len(self._cache),
                "current_memory_mb": self._current_memory_mb,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "evictions": self._evictions,
                "loads": self._loads,
                "cached_models": list(self._cache.keys())
            }
    
    def get_model_stats(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get statistics for a specific model."""
        with self._lock:
            if model_name not in self._cache:
                return None
            
            access_time = self._access_times.get(model_name)
            access_count = self._access_counts.get(model_name, 0)
            memory_usage = self._memory_usage.get(model_name, 0.0)
            
            return {
                "model_name": model_name,
                "memory_usage_mb": memory_usage,
                "access_count": access_count,
                "last_accessed": access_time.isoformat() if access_time else None,
                "cache_age_seconds": (datetime.now() - access_time).total_seconds() if access_time else None
            }
    
    def clear_cache(self) -> List[str]:
        """Clear all models from cache."""
        with self._lock:
            removed_models = list(self._cache.keys())
            
            self._cache.clear()
            self._access_times.clear()
            self._access_counts.clear()
            self._memory_usage.clear()
            self._current_memory_mb = 0.0
            
            logger.info(f"Cleared cache, removed {len(removed_models)} models")
            return removed_models
    
    def _can_fit_model(self, model_name: str, memory_usage_mb: float) -> bool:
        """Check if a model can fit in the cache."""
        # If model is already in cache, it can fit
        if model_name in self._cache:
            return True
        
        # Check model count limit
        if len(self._cache) >= self.max_models:
            return False
        
        # Check memory limit - ensure both values are numeric
        try:
            current_memory = float(self._current_memory_mb)
            new_memory = float(memory_usage_mb)
            if current_memory + new_memory > self.max_memory_mb:
                return False
        except (TypeError, ValueError):
            # If we can't convert to float, assume it fits
            return True
        
        return True
    
    def _evict_models_for_new_model(self, model_name: str, memory_usage_mb: float) -> bool:
        """Evict models to make space for a new model."""
        if len(self._cache) == 0:
            return True
        
        # Calculate required space
        required_space = memory_usage_mb
        if model_name in self._cache:
            # Model already in cache, just need to update it
            required_space = 0
        
        # If we need more space than we have, we can't fit the model
        if self._current_memory_mb + required_space > self.max_memory_mb:
            # Try to evict least recently used models
            while self._current_memory_mb + required_space > self.max_memory_mb and len(self._cache) > 0:
                if not self._evict_least_used():
                    return False
        
        return True
    
    def _evict_least_used(self) -> bool:
        """Evict the least recently used model."""
        if len(self._cache) == 0:
            return False
        
        # Find least recently used model
        lru_model = None
        oldest_time = datetime.now()
        
        for model_name, access_time in self._access_times.items():
            if access_time < oldest_time:
                oldest_time = access_time
                lru_model = model_name
        
        if lru_model:
            removed_model = self.remove_model(lru_model)
            if removed_model:
                self._evictions += 1
                logger.info(f"Evicted least recently used model: {lru_model}")
                return True
        
        return False
    
    def _evict_by_memory_pressure(self) -> bool:
        """Evict models due to memory pressure."""
        if self._current_memory_mb <= self.max_memory_mb:
            return True
        
        # Evict models until we're under the memory limit
        while self._current_memory_mb > self.max_memory_mb and len(self._cache) > 0:
            if not self._evict_least_used():
                return False
        
        return True
    
    def check_memory_pressure(self) -> bool:
        """Check if cache is under memory pressure and evict if needed."""
        with self._lock:
            return self._evict_by_memory_pressure()
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get memory usage for all cached models."""
        with self._lock:
            return self._memory_usage.copy()
    
    def get_total_memory_usage(self) -> float:
        """Get total memory usage of cached models."""
        with self._lock:
            return self._current_memory_mb
    
    def is_under_memory_pressure(self) -> bool:
        """Check if cache is under memory pressure."""
        with self._lock:
            return self._current_memory_mb > self.max_memory_mb
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get detailed cache information."""
        with self._lock:
            model_info = []
            for model_name in self._cache:
                stats = self.get_model_stats(model_name)
                if stats:
                    model_info.append(stats)
            
            return {
                "cache_stats": self.get_cache_stats(),
                "model_info": model_info,
                "memory_pressure": self.is_under_memory_pressure(),
                "cache_size": len(self._cache),
                "total_memory_mb": self._current_memory_mb
            }


# Global model cache instance
model_cache = ModelCache() 