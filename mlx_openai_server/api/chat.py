"""
Chat completions endpoint for the MLX OpenAI API Server.

This module provides the /v1/chat/completions endpoint that is compatible
with the OpenAI API format.
"""

import logging
from typing import Dict, Any

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse

from mlx_lm import generate
from mlx_lm.sample_utils import make_sampler
from ..core.model_manager import model_manager
from ..models.api_models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    create_chat_completion_response,
    create_error_response
)
from ..utils.config import config_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["chat"])


def format_messages_to_prompt(messages: list, tokenizer) -> str:
    """Convert chat messages to a prompt string."""
    try:
        # Check if tokenizer has chat template
        if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
            result = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            # Ensure we return a string
            if isinstance(result, list):
                return tokenizer.decode(result)
            return str(result)
        else:
            # Fallback: simple concatenation
            prompt = ""
            for message in messages:
                role = message.role
                content = message.content
                if role == "system":
                    prompt += f"System: {content}\n\n"
                elif role == "user":
                    prompt += f"User: {content}\n"
                elif role == "assistant":
                    prompt += f"Assistant: {content}\n"
                elif role == "function":
                    prompt += f"Function: {content}\n"
            return prompt
    except Exception as e:
        logger.error(f"Error formatting messages to prompt: {e}")
        # Fallback to simple concatenation
        return "\n".join([f"{msg.role}: {msg.content}" for msg in messages])


def get_generation_params(request: ChatCompletionRequest) -> Dict[str, Any]:
    """Extract generation parameters from the request."""
    params = {}
    
    # MLX-LM generate function parameters
    if request.max_tokens is not None:
        params["max_tokens"] = request.max_tokens
    if request.stop is not None:
        params["stop"] = request.stop
    
    # Create sampler with temperature and top_p
    temp = request.temperature if request.temperature is not None else 0.7
    top_p = request.top_p if request.top_p is not None else 0.9
    params["sampler"] = make_sampler(temp=temp, top_p=top_p)
    
    # Note: presence_penalty and frequency_penalty are not supported by MLX-LM
    # so we skip them to avoid errors
    
    return params


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """
    Handle chat completion requests.
    
    This endpoint is compatible with OpenAI's /v1/chat/completions endpoint.
    """
    try:
        logger.info(f"Chat completion request for model: {request.model}")
        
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
        
        # Convert messages to prompt
        prompt = format_messages_to_prompt(request.messages, tokenizer)
        
        # Get generation parameters
        generation_params = get_generation_params(request)
        
        # Generate response with parameters
        logger.info(f"Generating response with params: {generation_params}")
        
        # Set default max_tokens if not provided
        if 'max_tokens' not in generation_params:
            generation_params['max_tokens'] = 100000
        
        response_text = generate(
            model, 
            tokenizer, 
            prompt=prompt, 
            verbose=False,
            **generation_params
        )
        
        # Handle response (generate returns a list of tokens)
        if isinstance(response_text, list):
            response_text = tokenizer.decode(response_text)
        elif isinstance(response_text, str):
            pass  # Already a string
        else:
            response_text = str(response_text)
        
        # Estimate token usage (rough approximation)
        prompt_tokens = len(prompt.split())  # Very rough estimate
        completion_tokens = len(response_text.split())  # Very rough estimate
        
        # Create response
        response = create_chat_completion_response(
            model=request.model,
            content=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens
        )
        
        logger.info(f"Chat completion successful for model: {request.model}")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Error in chat completion: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


 