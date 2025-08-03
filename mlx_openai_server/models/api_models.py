"""
API models for the MLX OpenAI API Server.

This module defines the request and response models that are compatible
with the OpenAI API format.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A chat message in the conversation."""
    role: str = Field(..., description="The role of the message author")
    content: str = Field(..., description="The content of the message")


class ChatChoice(BaseModel):
    """A choice in the chat completion response."""
    index: int = Field(..., description="The index of the choice")
    message: ChatMessage = Field(..., description="The message content")
    finish_reason: Optional[str] = Field(None, description="The reason the model stopped generating")


class UsageInfo(BaseModel):
    """Token usage information."""
    prompt_tokens: int = Field(..., description="Number of tokens in the prompt")
    completion_tokens: int = Field(..., description="Number of tokens in the completion")
    total_tokens: int = Field(..., description="Total number of tokens used")


class ChatCompletionRequest(BaseModel):
    """Request model for chat completions."""
    model: str = Field(..., description="The model to use for completion")
    messages: List[ChatMessage] = Field(..., description="The messages to generate a response for")
    temperature: Optional[float] = Field(1.0, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: Optional[int] = Field(None, ge=1, description="Maximum number of tokens to generate")
    stream: Optional[bool] = Field(False, description="Whether to stream the response")
    
    # Additional parameters for compatibility
    top_p: Optional[float] = Field(1.0, ge=0.0, le=1.0, description="Nucleus sampling parameter")
    n: Optional[int] = Field(1, ge=1, le=128, description="Number of completions to generate")
    stop: Optional[Union[str, List[str]]] = Field(None, description="Stop sequences")
    presence_penalty: Optional[float] = Field(0.0, ge=-2.0, le=2.0, description="Presence penalty")
    frequency_penalty: Optional[float] = Field(0.0, ge=-2.0, le=2.0, description="Frequency penalty")
    logit_bias: Optional[Dict[str, float]] = Field(None, description="Logit bias")
    user: Optional[str] = Field(None, description="User identifier")


class ChatCompletionResponse(BaseModel):
    """Response model for chat completions."""
    id: str = Field(..., description="Unique identifier for the completion")
    object: str = Field("chat.completion", description="Object type")
    created: int = Field(..., description="Unix timestamp of creation")
    model: str = Field(..., description="The model used for completion")
    choices: List[ChatChoice] = Field(..., description="The completion choices")
    usage: UsageInfo = Field(..., description="Token usage information")


class ErrorResponse(BaseModel):
    """Error response model."""
    error: Dict[str, Any] = Field(..., description="Error information")


class ModelInfo(BaseModel):
    """Model information for the models endpoint."""
    id: str = Field(..., description="Model identifier")
    object: str = Field("model", description="Object type")
    created: int = Field(..., description="Unix timestamp of creation")
    owned_by: str = Field("mlx-openai-server", description="Owner of the model")


class ModelsResponse(BaseModel):
    """Response model for the models endpoint."""
    object: str = Field("list", description="Object type")
    data: List[ModelInfo] = Field(..., description="List of available models")


# Completions API Models
class CompletionRequest(BaseModel):
    """Request model for text completions."""
    model: str = Field(..., description="The model to use for completion")
    prompt: Union[str, List[str]] = Field(..., description="The prompt(s) to complete")
    suffix: Optional[str] = Field(None, description="Suffix to append to the prompt")
    max_tokens: Optional[int] = Field(None, ge=1, description="Maximum number of tokens to generate")
    temperature: Optional[float] = Field(1.0, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: Optional[float] = Field(1.0, ge=0.0, le=1.0, description="Nucleus sampling parameter")
    n: Optional[int] = Field(1, ge=1, le=128, description="Number of completions to generate")
    stream: Optional[bool] = Field(False, description="Whether to stream the response")
    logprobs: Optional[int] = Field(None, ge=0, le=5, description="Number of log probabilities to return")
    echo: Optional[bool] = Field(False, description="Whether to echo the prompt")
    stop: Optional[Union[str, List[str]]] = Field(None, description="Stop sequences")
    presence_penalty: Optional[float] = Field(0.0, ge=-2.0, le=2.0, description="Presence penalty")
    frequency_penalty: Optional[float] = Field(0.0, ge=-2.0, le=2.0, description="Frequency penalty")
    best_of: Optional[int] = Field(1, ge=1, le=20, description="Number of best completions to return")
    logit_bias: Optional[Dict[str, float]] = Field(None, description="Logit bias")
    user: Optional[str] = Field(None, description="User identifier")


class CompletionChoice(BaseModel):
    """A choice in the completion response."""
    text: str = Field(..., description="The generated text")
    index: int = Field(..., description="The index of the choice")
    logprobs: Optional[Dict[str, Any]] = Field(None, description="Log probabilities")
    finish_reason: Optional[str] = Field(None, description="The reason the model stopped generating")


class CompletionResponse(BaseModel):
    """Response model for text completions."""
    id: str = Field(..., description="Unique identifier for the completion")
    object: str = Field("text_completion", description="Object type")
    created: int = Field(..., description="Unix timestamp of creation")
    model: str = Field(..., description="The model used for completion")
    choices: List[CompletionChoice] = Field(..., description="The completion choices")
    usage: UsageInfo = Field(..., description="Token usage information")


# Embeddings API Models
class EmbeddingRequest(BaseModel):
    """Request model for embeddings."""
    model: str = Field(..., description="The model to use for embeddings")
    input: Union[str, List[str]] = Field(..., description="The text(s) to embed")
    encoding_format: Optional[str] = Field("float", description="The encoding format")
    dimensions: Optional[int] = Field(None, description="The number of dimensions")
    user: Optional[str] = Field(None, description="User identifier")


class EmbeddingData(BaseModel):
    """Embedding data."""
    object: str = Field("embedding", description="Object type")
    embedding: List[float] = Field(..., description="The embedding vector")
    index: int = Field(..., description="The index of the embedding")


class EmbeddingResponse(BaseModel):
    """Response model for embeddings."""
    object: str = Field("list", description="Object type")
    data: List[EmbeddingData] = Field(..., description="The embeddings")
    model: str = Field(..., description="The model used for embeddings")
    usage: UsageInfo = Field(..., description="Token usage information")


# Streaming Models
class ChatCompletionChunk(BaseModel):
    """A chunk in a streaming chat completion response."""
    id: str = Field(..., description="Unique identifier for the completion")
    object: str = Field("chat.completion.chunk", description="Object type")
    created: int = Field(..., description="Unix timestamp of creation")
    model: str = Field(..., description="The model used for completion")
    choices: List[Dict[str, Any]] = Field(..., description="The completion choices")


class CompletionChunk(BaseModel):
    """A chunk in a streaming completion response."""
    id: str = Field(..., description="Unique identifier for the completion")
    object: str = Field("text_completion.chunk", description="Object type")
    created: int = Field(..., description="Unix timestamp of creation")
    model: str = Field(..., description="The model used for completion")
    choices: List[Dict[str, Any]] = Field(..., description="The completion choices")


def create_chat_completion_response(
    model: str,
    content: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop"
) -> ChatCompletionResponse:
    """Create a chat completion response."""
    return ChatCompletionResponse(
        id=f"chatcmpl-{int(datetime.now().timestamp())}",
        created=int(datetime.now().timestamp()),
        model=model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason=finish_reason
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens
        )
    )


def create_error_response(
    message: str,
    error_type: str = "invalid_request_error",
    status_code: int = 400
) -> ErrorResponse:
    """Create an error response."""
    return ErrorResponse(
        error={
            "message": message,
            "type": error_type,
            "code": status_code
        }
    )


def create_completion_response(
    model: str,
    text: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop"
) -> CompletionResponse:
    """Create a completion response."""
    return CompletionResponse(
        id=f"cmpl-{int(datetime.now().timestamp())}",
        created=int(datetime.now().timestamp()),
        model=model,
        choices=[
            CompletionChoice(
                text=text,
                index=0,
                finish_reason=finish_reason
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens
        )
    )


def create_embedding_response(
    model: str,
    embeddings: List[List[float]],
    prompt_tokens: int = 0,
    total_tokens: int = 0
) -> EmbeddingResponse:
    """Create an embedding response."""
    embedding_data = [
        EmbeddingData(
            object="embedding",
            embedding=embedding,
            index=i
        )
        for i, embedding in enumerate(embeddings)
    ]
    
    return EmbeddingResponse(
        object="list",
        data=embedding_data,
        model=model,
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=total_tokens
        )
    ) 