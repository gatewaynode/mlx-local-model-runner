"""
Admin API endpoints for the MLX OpenAI API Server.

This module provides administrative endpoints for model management,
cache control, and system monitoring.
"""

import logging
from typing import Dict, List, Any, Optional
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.responses import JSONResponse

from ..core.model_manager import model_manager
from ..core.model_cache import model_cache
from ..core.token_tracker import token_tracker
from ..core.memory_monitor import memory_monitor
from ..core.logging import api_logger
from ..utils.model_validation import model_validator
from ..utils.config import config_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


def verify_admin_access(api_key: Optional[str] = Query(None, description="Admin API key")):
    """Verify admin access (placeholder for future authentication)."""
    # TODO: Implement proper admin authentication
    return True


@router.get("/models")
async def list_models_admin(
    include_metadata: bool = Query(True, description="Include model metadata"),
    include_cache_info: bool = Query(True, description="Include cache information")
):
    """Get detailed list of all models with admin information."""
    try:
        available_models = model_manager.list_available_models()
        loaded_models = model_manager.get_loaded_models()
        
        models_info = []
        for model_name in available_models:
            model_info = {
                "name": model_name,
                "loaded": model_name in loaded_models,
                "cached": model_cache.has_model(model_name)
            }
            
            if include_metadata:
                metadata = model_manager.get_model_metadata(model_name)
                if metadata:
                    model_info["metadata"] = {
                        "model_type": metadata.model_type,
                        "parameters": metadata.parameters,
                        "context_length": metadata.context_length,
                        "load_count": metadata.load_count,
                        "last_accessed": metadata.last_accessed.isoformat() if metadata.last_accessed else None
                    }
            
            if include_cache_info and model_name in loaded_models:
                cache_stats = model_cache.get_model_stats(model_name)
                if cache_stats:
                    model_info["cache_stats"] = cache_stats
            
            models_info.append(model_info)
        
        return {
            "models": models_info,
            "total_available": len(available_models),
            "total_loaded": len(loaded_models),
            "total_cached": len(model_cache.get_cached_models())
        }
        
    except Exception as e:
        logger.error(f"Error in admin list_models: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/models/{model_name}/load")
async def load_model_admin(model_name: str):
    """Load a model via admin endpoint."""
    try:
        # Validate model exists
        available_models = model_manager.list_available_models()
        if model_name not in available_models:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found. Available models: {available_models}"
            )
        
        # Check if already loaded
        if model_manager.is_model_loaded(model_name):
            return {
                "success": True,
                "message": f"Model '{model_name}' is already loaded",
                "model_name": model_name
            }
        
        # Load the model
        load_result = model_manager.load_model(model_name)
        
        if load_result.success:
            # Add to cache
            if load_result.model_instance:
                model_cache.put_model(model_name, load_result.model_instance)
            
            return {
                "success": True,
                "message": f"Model '{model_name}' loaded successfully",
                "model_name": model_name,
                "load_time_seconds": load_result.load_time_seconds,
                "memory_usage_mb": load_result.memory_usage_mb
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load model '{model_name}': {load_result.error_message}"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in admin load_model: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/models/{model_name}/unload")
async def unload_model_admin(model_name: str):
    """Unload a model via admin endpoint."""
    try:
        # Check if model is loaded
        if not model_manager.is_model_loaded(model_name):
            return {
                "success": True,
                "message": f"Model '{model_name}' is not loaded",
                "model_name": model_name
            }
        
        # Unload the model
        unload_result = model_manager.unload_model(model_name)
        
        if unload_result.success:
            # Remove from cache
            model_cache.remove_model(model_name)
            
            return {
                "success": True,
                "message": f"Model '{model_name}' unloaded successfully",
                "model_name": model_name,
                "unload_time_seconds": unload_result.unload_time_seconds,
                "memory_freed_mb": unload_result.memory_freed_mb
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to unload model '{model_name}': {unload_result.error_message}"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in admin unload_model: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/models/{model_name}/validate")
async def validate_model_admin(model_name: str):
    """Validate a model via admin endpoint."""
    try:
        # Check if model exists
        available_models = model_manager.list_available_models()
        if model_name not in available_models:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found. Available models: {available_models}"
            )
        
        # Validate the model
        validation_result = model_manager.validate_model(model_name)
        
        return {
            "model_name": model_name,
            "is_valid": validation_result.is_valid,
            "validation_errors": validation_result.validation_errors,
            "warnings": validation_result.warnings,
            "metadata": {
                "model_type": validation_result.metadata.model_type,
                "parameters": validation_result.metadata.parameters,
                "context_length": validation_result.metadata.context_length
            } if validation_result.metadata else None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in admin validate_model: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/cache")
async def get_cache_info():
    """Get detailed cache information."""
    try:
        cache_info = model_cache.get_cache_info()
        return cache_info
        
    except Exception as e:
        logger.error(f"Error in admin get_cache_info: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/cache/clear")
async def clear_cache():
    """Clear the model cache."""
    try:
        removed_models = model_cache.clear_cache()
        
        return {
            "success": True,
            "message": f"Cache cleared successfully",
            "removed_models": removed_models,
            "removed_count": len(removed_models)
        }
        
    except Exception as e:
        logger.error(f"Error in admin clear_cache: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/cache/evict")
async def evict_cache():
    """Evict models from cache due to memory pressure."""
    try:
        was_under_pressure = model_cache.is_under_memory_pressure()
        success = model_cache.check_memory_pressure()
        
        return {
            "success": success,
            "was_under_pressure": was_under_pressure,
            "is_under_pressure": model_cache.is_under_memory_pressure(),
            "current_memory_mb": model_cache.get_total_memory_usage(),
            "max_memory_mb": model_cache.max_memory_mb
        }
        
    except Exception as e:
        logger.error(f"Error in admin evict_cache: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/stats")
async def get_system_stats():
    """Get comprehensive system statistics."""
    try:
        # Model manager stats
        model_stats = model_manager.get_statistics()
        
        # Cache stats
        cache_stats = model_cache.get_cache_stats()
        
        # Token tracker stats
        token_stats = token_tracker.get_global_stats()
        
        # Memory monitor stats
        memory_stats = memory_monitor.get_memory_summary()
        
        # Configuration
        config = config_manager.get_model_config()
        
        return {
            "timestamp": datetime.now().isoformat(),
            "model_manager": model_stats,
            "cache": cache_stats,
            "token_tracker": token_stats,
            "memory_monitor": memory_stats,
            "configuration": {
                "models_directory": config.models_directory,
                "max_models_in_memory": config.max_models_in_memory,
                "mlx_device": config.mlx_device,
                "default_model": config.default_model
            }
        }
        
    except Exception as e:
        logger.error(f"Error in admin get_system_stats: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/logs")
async def get_recent_logs(
    limit: int = Query(100, ge=1, le=1000, description="Number of log entries to return"),
    level: Optional[str] = Query(None, description="Filter by log level"),
    event_type: Optional[str] = Query(None, description="Filter by event type")
):
    """Get recent system logs."""
    try:
        if event_type:
            logs = api_logger.get_logs_by_event(event_type, limit)
        else:
            logs = api_logger.get_recent_logs(limit, level)
        
        return {
            "logs": logs,
            "count": len(logs),
            "limit": limit,
            "level_filter": level,
            "event_type_filter": event_type
        }
        
    except Exception as e:
        logger.error(f"Error in admin get_recent_logs: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/logs/clear")
async def clear_logs():
    """Clear system logs."""
    try:
        api_logger.clear_logs()
        
        return {
            "success": True,
            "message": "System logs cleared successfully"
        }
        
    except Exception as e:
        logger.error(f"Error in admin clear_logs: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/health")
async def admin_health_check():
    """Comprehensive health check for admin monitoring."""
    try:
        # Basic system checks
        available_models = model_manager.list_available_models()
        loaded_models = model_manager.get_loaded_models()
        cached_models = model_cache.get_cached_models()
        
        # Memory checks
        total_memory = model_manager.get_total_memory_usage()
        cache_memory = model_cache.get_total_memory_usage()
        memory_pressure = model_cache.is_under_memory_pressure()
        
        # Configuration check
        config = config_manager.get_model_config()
        config_errors = config_manager.validate_config()
        
        health_status = "healthy"
        issues = []
        
        # Check for issues
        if memory_pressure:
            health_status = "warning"
            issues.append("Memory pressure detected")
        
        if config_errors:
            health_status = "error"
            issues.extend(config_errors)
        
        if len(loaded_models) > config.max_models_in_memory:
            health_status = "warning"
            issues.append("More models loaded than configured maximum")
        
        return {
            "status": health_status,
            "timestamp": datetime.now().isoformat(),
            "issues": issues,
            "metrics": {
                "available_models": len(available_models),
                "loaded_models": len(loaded_models),
                "cached_models": len(cached_models),
                "total_memory_mb": total_memory,
                "cache_memory_mb": cache_memory,
                "memory_pressure": memory_pressure
            },
            "configuration": {
                "models_directory": config.models_directory,
                "max_models_in_memory": config.max_models_in_memory,
                "mlx_device": config.mlx_device
            }
        }
        
    except Exception as e:
        logger.error(f"Error in admin health_check: {e}")
        return {
            "status": "error",
            "timestamp": datetime.now().isoformat(),
            "issues": [f"Health check failed: {str(e)}"],
            "metrics": {},
            "configuration": {}
        } 