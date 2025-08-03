"""
Text completions endpoint for the MLX OpenAI API Server.

This module provides the /v1/completions endpoint that is compatible
with the OpenAI API format.
"""

import logging
from typing import Dict, Any, Union, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from mlx_lm import generate
from ..core.model_manager import model_manager
from ..models.api_models import (
    CompletionRequest,
    CompletionResponse,
    create_completion_response,
    create_error_response
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["completions"])


def format_prompt_to_text(prompt: Union[str, List[str]]) -> str:
    """Convert prompt(s) to a single text string."""
    if isinstance(prompt, list):
        return "\n".join(prompt)
    return str(prompt)


def get_generation_params(request: CompletionRequest) -> Dict[str, Any]:
    """Extract generation parameters from the request."""
    params = {}
    
    # MLX-LM generate function parameters
    if request.temperature is not None:
        params["temperature"] = request.temperature
    if request.max_tokens is not None:
        params["max_tokens"] = request.max_tokens
    if request.top_p is not None:
        params["top_p"] = request.top_p
    if request.stop is not None:
        params["stop"] = request.stop
    
    # Note: presence_penalty and frequency_penalty are not supported by MLX-LM
    # so we skip them to avoid errors
    
    return params


@router.post("/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    """
    Handle text completion requests.
    
    This endpoint is compatible with OpenAI's /v1/completions endpoint.
    """
    try:
        logger.info(f"Completion request for model: {request.model}")
        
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
        
        # Convert prompt to text
        prompt_text = format_prompt_to_text(request.prompt)
        
        # Add suffix if provided
        if request.suffix:
            prompt_text += request.suffix
        
        # Get generation parameters
        generation_params = get_generation_params(request)
        
        # Generate response
        logger.info(f"Generating completion with params: {generation_params}")
        response_text = generate(
            model, 
            tokenizer, 
            prompt=prompt_text, 
            verbose=False
        )
        
        # Handle response (generate returns a list of tokens)
        if isinstance(response_text, list):
            response_text = tokenizer.decode(response_text)
        elif isinstance(response_text, str):
            pass  # Already a string
        else:
            response_text = str(response_text)
        
        # Echo prompt if requested
        if request.echo:
            response_text = prompt_text + response_text
        
        # Estimate token usage (rough approximation)
        prompt_tokens = len(prompt_text.split())  # Very rough estimate
        completion_tokens = len(response_text.split()) - prompt_tokens if request.echo else len(response_text.split())
        
        # Create response
        response = create_completion_response(
            model=request.model,
            text=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens
        )
        
        logger.info(f"Completion successful for model: {request.model}")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Error in completion: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        ) 