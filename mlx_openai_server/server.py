"""
Main FastAPI server for the MLX OpenAI API Server.

This module creates and configures the FastAPI application with all
the necessary endpoints and middleware.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.chat import router as chat_router
from .api.completions import router as completions_router
from .api.models import router as models_router
from .api.embeddings import router as embeddings_router
from .api.admin import router as admin_router
from .core.model_manager import model_manager
from .utils.config import config_manager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup
    logger.info("🚀 Starting MLX OpenAI API Server...")
    
    # Load configuration
    config = config_manager.get_model_config()
    logger.info(f"📁 Models directory: {config.models_directory}")
    logger.info(f"📦 Max models in memory: {config.max_models_in_memory}")
    logger.info(f"🔧 MLX device: {config.mlx_device}")
    
    # List available models
    available_models = model_manager.list_available_models()
    logger.info(f"📋 Available models: {len(available_models)}")
    for model in available_models:
        logger.info(f"   • {model}")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down MLX OpenAI API Server...")
    model_manager.cleanup()
    logger.info("✅ Server shutdown complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    
    # Get server configuration
    server_config = config_manager.get_server_config()
    
    app = FastAPI(
        title="MLX OpenAI API Server",
        description="Local OpenAI API-compatible server using MLX on Apple Silicon",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # Add CORS middleware
    if server_config.enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=server_config.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    # Add global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": "Internal server error",
                    "type": "internal_error",
                    "code": 500
                }
            }
        )
    
    # Add health check endpoint
    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "service": "mlx-openai-server",
            "version": "0.1.0"
        }
    
    # Add root endpoint
    @app.get("/")
    async def root():
        """Root endpoint with server information."""
        return {
            "message": "MLX OpenAI API Server",
            "description": "Local OpenAI API-compatible server using MLX on Apple Silicon",
            "version": "0.1.0",
            "docs": "/docs",
            "health": "/health",
                                "endpoints": {
                        "chat_completions": "/v1/chat/completions",
                        "completions": "/v1/completions",
                        "models": "/v1/models",
                        "embeddings": "/v1/embeddings"
                    },
                    "admin_endpoints": {
                        "models": "/admin/models",
                        "cache": "/admin/cache",
                        "stats": "/admin/stats",
                        "logs": "/admin/logs",
                        "health": "/admin/health"
                    }
        }
    
    # Include routers
    app.include_router(chat_router)
    app.include_router(completions_router)
    app.include_router(models_router)
    app.include_router(embeddings_router)
    app.include_router(admin_router)
    
    return app


# Create the application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    server_config = config_manager.get_server_config()
    
    uvicorn.run(
        "mlx_openai_server.server:app",
        host=server_config.host,
        port=server_config.port,
        reload=False,
        log_level=server_config.log_level.lower()
    ) 