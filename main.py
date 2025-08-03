"""
Enhanced main.py demonstrating the MLX OpenAI API server model management.

This example shows how to use the ModelManager to load models, generate responses,
and manage memory efficiently.
"""

import asyncio
import logging
from mlx_openai_server.core.model_manager import model_manager
from mlx_openai_server.utils.config import config_manager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Main function demonstrating enhanced model management."""
    
    # Load configuration
    config = config_manager.get_model_config()
    logger.info(f"Using models directory: {config.models_directory}")
    logger.info(f"Max models in memory: {config.max_models_in_memory}")
    
    # List available models
    available_models = model_manager.list_available_models()
    logger.info(f"Available models: {available_models}")
    
    if not available_models:
        logger.warning("No models found in the models directory!")
        logger.info("Please ensure you have models in the configured directory.")
        return
    
    # Use the first available model (or a specific one)
    model_name = available_models[0] if available_models else "mlx-community/GLM-4.5-4bit"
    logger.info(f"Using model: {model_name}")
    
    # Validate the model before loading
    validation_result = model_manager.validate_model(model_name)
    if not validation_result.is_valid:
        logger.error(f"Model validation failed: {validation_result.validation_errors}")
        return
    
    if validation_result.warnings:
        logger.warning(f"Model validation warnings: {validation_result.warnings}")
    
    # Load the model
    logger.info(f"Loading model: {model_name}")
    load_result = model_manager.load_model(model_name)
    
    if not load_result.success:
        logger.error(f"Failed to load model: {load_result.error_message}")
        return
    
    logger.info(f"Model loaded successfully in {load_result.load_time_seconds:.2f}s")
    logger.info(f"Memory usage: {load_result.memory_usage_mb:.2f} MB")
    
    # Get the model instance
    model_instance = load_result.model_instance
    model = model_instance.model
    tokenizer = model_instance.tokenizer
    
    # Generate a response
    prompt = "Hello, how are you today?"
    logger.info(f"Generating response for prompt: {prompt}")
    
    try:
        # Check if tokenizer has chat template
        if tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": prompt}]
            formatted_prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt
        
        # Generate response
        from mlx_lm import generate
        response = generate(model, tokenizer, prompt=formatted_prompt, verbose=True)
        
        logger.info(f"Generated response: {response}")
        
    except Exception as e:
        logger.error(f"Error generating response: {e}")
    
    # Show model manager statistics
    stats = model_manager.get_statistics()
    logger.info("Model Manager Statistics:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")
    
    # Show memory usage
    memory_usage = model_manager.get_memory_usage()
    logger.info(f"Memory usage by model: {memory_usage}")
    
    # Cleanup (optional - for demonstration)
    logger.info("Cleaning up...")
    unload_result = model_manager.unload_model(model_name)
    if unload_result.success:
        logger.info(f"Model unloaded successfully, freed {unload_result.memory_freed_mb:.2f} MB")
    else:
        logger.warning(f"Failed to unload model: {unload_result.error_message}")


if __name__ == "__main__":
    main()
