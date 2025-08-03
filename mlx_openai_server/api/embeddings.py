"""
Embeddings endpoint for the MLX OpenAI API Server.

This module provides the /v1/embeddings endpoint that is compatible
with the OpenAI API format.
"""

import logging
from typing import Dict, Any, Union, List

from fastapi import APIRouter, HTTPException

from ..core.model_manager import model_manager
from ..models.api_models import (
    EmbeddingRequest,
    EmbeddingResponse,
    create_embedding_response,
    create_error_response
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["embeddings"])


def generate_embeddings(texts: Union[str, List[str]], model, tokenizer) -> List[List[float]]:
    """
    Generate embeddings for the given texts.
    
    Note: This is a placeholder implementation. MLX-LM doesn't have
    built-in embedding generation, so we'll return dummy embeddings
    for now. In a real implementation, you would need to:
    1. Use a model that supports embeddings
    2. Extract embeddings from the model's hidden states
    3. Or use a separate embedding model
    """
    # For now, return dummy embeddings
    # In a real implementation, you would extract embeddings from the model
    embedding_dim = 768  # Common embedding dimension
    
    if isinstance(texts, str):
        texts = [texts]
    
    embeddings = []
    for text in texts:
        # Generate a dummy embedding based on the text length
        # This is just for demonstration - replace with actual embedding generation
        import hashlib
        import struct
        
        # Create a deterministic "embedding" based on text hash
        text_hash = hashlib.md5(text.encode()).digest()
        embedding = []
        for i in range(0, min(len(text_hash), embedding_dim // 4), 4):
            if i + 4 <= len(text_hash):
                val = struct.unpack('f', text_hash[i:i+4])[0]
                embedding.append(val)
        
        # Pad or truncate to embedding_dim
        while len(embedding) < embedding_dim:
            embedding.append(0.0)
        embedding = embedding[:embedding_dim]
        
        embeddings.append(embedding)
    
    return embeddings


@router.post("/embeddings", response_model=EmbeddingResponse)
async def embeddings(request: EmbeddingRequest):
    """
    Handle embedding requests.
    
    This endpoint is compatible with OpenAI's /v1/embeddings endpoint.
    """
    try:
        logger.info(f"Embedding request for model: {request.model}")
        
        # Validate model exists
        available_models = model_manager.list_available_models()
        if request.model not in available_models:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{request.model}' not found. Available models: {available_models}"
            )
        
        # Validate model is valid
        validation_result = model_manager.validate_model(request.model)
        if not validation_result.is_valid:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{request.model}' is invalid: {validation_result.validation_errors}"
            )
        
        # Load the model
        load_result = model_manager.load_model(request.model)
        if not load_result.success:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load model '{request.model}': {load_result.error_message}"
            )
        
        model_instance = load_result.model_instance
        model = model_instance.model
        tokenizer = model_instance.tokenizer
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(request.input) if isinstance(request.input, list) else 1} text(s)")
        embeddings = generate_embeddings(request.input, model, tokenizer)
        
        # Estimate token usage (rough approximation)
        if isinstance(request.input, list):
            total_tokens = sum(len(text.split()) for text in request.input)
        else:
            total_tokens = len(request.input.split())
        
        # Create response
        response = create_embedding_response(
            model=request.model,
            embeddings=embeddings,
            prompt_tokens=total_tokens,
            total_tokens=total_tokens
        )
        
        logger.info(f"Embedding generation successful for model: {request.model}")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Error in embedding generation: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        ) 