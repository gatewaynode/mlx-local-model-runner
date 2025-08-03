"""
Models endpoint for the MLX OpenAI API Server.

This module provides the /v1/models endpoint that is compatible
with the OpenAI API format.
"""

import logging
from typing import Dict, Any

from fastapi import APIRouter, HTTPException

from ..core.model_manager import model_manager
from ..models.api_models import ModelsResponse, ModelInfo

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["models"])


@router.get("/models", response_model=ModelsResponse)
async def list_models():
    """
    List available models.
    
    This endpoint is compatible with OpenAI's /v1/models endpoint.
    """
    try:
        available_models = model_manager.list_available_models()
        
        models_data = []
        for model_name in available_models:
            validation_result = model_manager.validate_model(model_name)
            
            model_info = {
                "id": model_name,
                "object": "model",
                "created": int(validation_result.metadata.created_at.timestamp()) if validation_result.metadata else 0,
                "owned_by": "mlx-openai-server"
            }
            
            if validation_result.metadata:
                model_info.update({
                    "parameters": validation_result.metadata.parameters,
                    "context_length": validation_result.metadata.context_length
                })
            
            models_data.append(model_info)
        
        return ModelsResponse(
            object="list",
            data=models_data
        )
        
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        ) 