"""
Validation utilities for the MLX OpenAI API Server.

This module provides validation functions for API requests and responses
to ensure OpenAI API compatibility.
"""

import logging
from typing import Dict, Any, List, Optional, Union
from pydantic import ValidationError

from ..models.api_models import (
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingRequest,
    ChatCompletionResponse,
    CompletionResponse,
    EmbeddingResponse
)

logger = logging.getLogger(__name__)


def validate_chat_completion_request(data: Dict[str, Any]) -> ChatCompletionRequest:
    """Validate and create a ChatCompletionRequest from raw data."""
    try:
        return ChatCompletionRequest(**data)
    except ValidationError as e:
        logger.error(f"Chat completion request validation error: {e}")
        raise ValueError(f"Invalid chat completion request: {e}")


def validate_completion_request(data: Dict[str, Any]) -> CompletionRequest:
    """Validate and create a CompletionRequest from raw data."""
    try:
        return CompletionRequest(**data)
    except ValidationError as e:
        logger.error(f"Completion request validation error: {e}")
        raise ValueError(f"Invalid completion request: {e}")


def validate_embedding_request(data: Dict[str, Any]) -> EmbeddingRequest:
    """Validate and create an EmbeddingRequest from raw data."""
    try:
        return EmbeddingRequest(**data)
    except ValidationError as e:
        logger.error(f"Embedding request validation error: {e}")
        raise ValueError(f"Invalid embedding request: {e}")


def validate_model_name(model_name: str, available_models: List[str]) -> bool:
    """Validate that a model name exists in the available models."""
    if not model_name:
        return False
    return model_name in available_models


def validate_temperature(temperature: Optional[float]) -> bool:
    """Validate temperature parameter."""
    if temperature is None:
        return True
    return 0.0 <= temperature <= 2.0


def validate_max_tokens(max_tokens: Optional[int]) -> bool:
    """Validate max_tokens parameter."""
    if max_tokens is None:
        return True
    return max_tokens >= 1


def validate_top_p(top_p: Optional[float]) -> bool:
    """Validate top_p parameter."""
    if top_p is None:
        return True
    return 0.0 <= top_p <= 1.0


def validate_presence_penalty(presence_penalty: Optional[float]) -> bool:
    """Validate presence_penalty parameter."""
    if presence_penalty is None:
        return True
    return -2.0 <= presence_penalty <= 2.0


def validate_frequency_penalty(frequency_penalty: Optional[float]) -> bool:
    """Validate frequency_penalty parameter."""
    if frequency_penalty is None:
        return True
    return -2.0 <= frequency_penalty <= 2.0


def validate_n(n: Optional[int]) -> bool:
    """Validate n parameter."""
    if n is None:
        return True
    return 1 <= n <= 128


def validate_best_of(best_of: Optional[int]) -> bool:
    """Validate best_of parameter."""
    if best_of is None:
        return True
    return 1 <= best_of <= 20


def validate_logprobs(logprobs: Optional[int]) -> bool:
    """Validate logprobs parameter."""
    if logprobs is None:
        return True
    return 0 <= logprobs <= 5


def validate_stop_sequences(stop: Optional[Union[str, List[str]]]) -> bool:
    """Validate stop sequences parameter."""
    if stop is None:
        return True
    if isinstance(stop, str):
        return len(stop) > 0
    if isinstance(stop, list):
        return all(len(s) > 0 for s in stop)
    return False


def validate_logit_bias(logit_bias: Optional[Dict[str, float]]) -> bool:
    """Validate logit_bias parameter."""
    if logit_bias is None:
        return True
    # Check that all values are finite numbers
    return all(isinstance(v, (int, float)) and not (v != v) for v in logit_bias.values())


def validate_user(user: Optional[str]) -> bool:
    """Validate user parameter."""
    if user is None:
        return True
    return len(user) > 0 and len(user) <= 64


def validate_encoding_format(encoding_format: Optional[str]) -> bool:
    """Validate encoding_format parameter."""
    if encoding_format is None:
        return True
    return encoding_format in ["float", "base64"]


def validate_dimensions(dimensions: Optional[int]) -> bool:
    """Validate dimensions parameter."""
    if dimensions is None:
        return True
    return dimensions > 0


def validate_chat_messages(messages: List[Dict[str, Any]]) -> bool:
    """Validate chat messages structure."""
    if not messages:
        return False
    
    valid_roles = {"system", "user", "assistant", "function"}
    
    for message in messages:
        if not isinstance(message, dict):
            return False
        
        role = message.get("role")
        content = message.get("content")
        
        if role not in valid_roles:
            return False
        
        if not isinstance(content, str):
            return False
        
        if len(content) == 0:
            return False
    
    return True


def validate_prompt(prompt: Union[str, List[str]]) -> bool:
    """Validate prompt parameter."""
    if isinstance(prompt, str):
        return len(prompt) > 0
    elif isinstance(prompt, list):
        return all(isinstance(p, str) and len(p) > 0 for p in prompt)
    return False


def validate_embedding_input(input_data: Union[str, List[str]]) -> bool:
    """Validate embedding input parameter."""
    if isinstance(input_data, str):
        return len(input_data) > 0
    elif isinstance(input_data, list):
        return all(isinstance(text, str) and len(text) > 0 for text in input_data)
    return False


def create_validation_error_response(
    field: str,
    message: str,
    error_type: str = "invalid_request_error"
) -> Dict[str, Any]:
    """Create a standardized validation error response."""
    return {
        "error": {
            "message": f"Validation error for field '{field}': {message}",
            "type": error_type,
            "param": field,
            "code": "validation_error"
        }
    }


def sanitize_request_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize request data by removing sensitive information."""
    sanitized = data.copy()
    
    # Remove sensitive fields that shouldn't be logged
    sensitive_fields = ["api_key", "authorization", "password", "token"]
    for field in sensitive_fields:
        if field in sanitized:
            sanitized[field] = "[REDACTED]"
    
    return sanitized 