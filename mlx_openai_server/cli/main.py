#!/usr/bin/env python3
"""
Main CLI entry point for the MLX OpenAI API Server.

This module provides a Click-based command-line interface with a REPL
for managing models and testing the server functionality.
"""

import os
import sys
import logging
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.layout import Layout
from rich.columns import Columns

# Add the project root to the path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from mlx_openai_server.core.model_manager import model_manager
from mlx_openai_server.utils.config import config_manager, ConfigManager
from mlx_openai_server.core.token_tracker import token_tracker
from mlx_openai_server.core.memory_monitor import memory_monitor
from mlx_openai_server.core.logging import api_logger
from mlx_openai_server.core.model_cache import model_cache
from mlx_openai_server.utils.model_validation import model_validator
from mlx_openai_server.utils.security import security_guard
from mlx_openai_server.models.usage_models import TokenUsage, RequestStatus
from mlx_lm import generate
from mlx_lm.sample_utils import make_sampler

# Configure rich console
console = Console()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print the application banner."""
    banner = Text("🚀 MLX OpenAI API Server", style="bold blue")
    subtitle = Text("Local OpenAI API-compatible server using MLX on Apple Silicon", style="dim")
    
    panel = Panel(
        f"{banner}\n{subtitle}",
        border_style="blue",
        padding=(1, 2)
    )
    console.print(panel)


def print_separator(title: str):
    """Print a separator with title."""
    console.print(f"\n[bold blue]{'='*60}[/bold blue]")
    console.print(f"[bold]{title}[/bold]")
    console.print(f"[bold blue]{'='*60}[/bold blue]")


def _select_file_interactive(search_directory: Optional[str], operation: str) -> Optional[str]:
    """Interactive file selection for analyze and decompile operations."""
    # Use models directory as default if no directory specified
    if not search_directory:
        search_directory = model_manager.models_directory
    
    console.print(f"📁 Searching for files in: [cyan]{search_directory}[/cyan]")
    
    # Find all potential files (pickle files and other interesting files)
    pickle_extensions = ['.pkl', '.pickle', '.pth', '.pt']
    other_extensions = ['.safetensors', '.bin', '.json', '.jsonl', '.txt', '.md']
    
    found_files = []
    
    try:
        search_path = Path(search_directory)
        if not search_path.exists():
            console.print(f"[red]❌ Directory not found: {search_directory}[/red]")
            return None
        
        # Search for pickle files first
        for ext in pickle_extensions:
            found_files.extend(search_path.rglob(f"*{ext}"))
        
        # If no pickle files found, show other interesting files
        if not found_files:
            console.print(f"[yellow]⚠️  No pickle files found. Showing other files that might be interesting:[/yellow]")
            for ext in other_extensions:
                found_files.extend(search_path.rglob(f"*{ext}"))
        
        if not found_files:
            console.print(f"[yellow]⚠️  No files found in {search_directory}[/yellow]")
            return None
        
        # Sort files by size (largest first) and type for better organization
        found_files.sort(key=lambda x: (x.suffix.lower(), -x.stat().st_size if x.exists() else 0))
        
        # Pagination settings
        page_size = 15  # Show 15 files per page
        total_files = len(found_files)
        total_pages = (total_files + page_size - 1) // page_size
        current_page = 1
        
        while True:
            # Calculate start and end indices for current page
            start_idx = (current_page - 1) * page_size
            end_idx = min(start_idx + page_size, total_files)
            page_files = found_files[start_idx:end_idx]
            
            # Create selection table for current page
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("#", style="dim", width=3)
            table.add_column("File Path", style="cyan")
            table.add_column("Size", style="green")
            table.add_column("Type", style="yellow")
            
            for i, file_path in enumerate(page_files, start_idx + 1):
                try:
                    size = file_path.stat().st_size
                    size_str = f"{size:,} bytes" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
                    file_type = file_path.suffix.lower()
                    table.add_row(str(i), str(file_path), size_str, file_type)
                except OSError:
                    # Skip files we can't access
                    continue
            
            console.print(table)
            
            # Show pagination info
            console.print(f"\n📄 Page [cyan]{current_page}[/cyan] of [cyan]{total_pages}[/cyan] ([cyan]{total_files}[/cyan] total files)")
            
            # Show navigation options
            if total_pages > 1:
                nav_options = []
                if current_page > 1:
                    nav_options.append("'p' for previous page")
                if current_page < total_pages:
                    nav_options.append("'n' for next page")
                if nav_options:
                    console.print(f"Navigation: {', '.join(nav_options)}")
            
            console.print(f"🔢 Enter the number of the file to {operation} (or 'q' to quit):")
            
            try:
                choice = Prompt.ask("[bold cyan]Selection>[/bold cyan]").strip().lower()
                
                if choice in ['q', 'quit', 'exit']:
                    console.print("👋 Cancelled.")
                    return None
                elif choice == 'p' and current_page > 1:
                    current_page -= 1
                    console.clear()
                    console.print(f"📁 Searching for files in: [cyan]{search_directory}[/cyan]")
                    if not found_files:
                        console.print(f"[yellow]⚠️  No pickle files found. Showing other files that might be interesting:[/yellow]")
                    continue
                elif choice == 'n' and current_page < total_pages:
                    current_page += 1
                    console.clear()
                    console.print(f"📁 Searching for files in: [cyan]{search_directory}[/cyan]")
                    if not found_files:
                        console.print(f"[yellow]⚠️  No pickle files found. Showing other files that might be interesting:[/yellow]")
                    continue
                else:
                    # Try to parse as number
                    choice_num = int(choice)
                    if 1 <= choice_num <= total_files:
                        selected_file = str(found_files[choice_num - 1])
                        console.print(f"✅ Selected: [cyan]{selected_file}[/cyan]")
                        return selected_file
                    else:
                        console.print(f"❌ Please enter a number between 1 and {total_files}")
                        continue
                        
            except ValueError:
                console.print("❌ Please enter a valid number or navigation command")
                continue
            except KeyboardInterrupt:
                console.print("\n👋 Cancelled.")
                return None
            
    except Exception as e:
        console.print(f"[red]❌ Error searching directory: {e}[/red]")
        return None


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--config', '-c', type=click.Path(exists=True), help='Configuration file path')
@click.pass_context
def cli(ctx, verbose: bool, config: Optional[str]):
    """MLX OpenAI API Server - Command Line Interface
    
    A local OpenAI API-compatible server using MLX on Apple Silicon.
    """
    # Ensure context object exists
    ctx.ensure_object(dict)
    
    # Set up context
    ctx.obj['verbose'] = verbose
    ctx.obj['config_file'] = config
    
    # Configure logging level
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Print banner
    print_banner()


@cli.command()
@click.pass_context
def status(ctx):
    """Show current server status and loaded models."""
    print_separator("SERVER STATUS")
    
    # Configuration info
    config = config_manager.get_model_config()
    console.print(f"📁 Models directory: [cyan]{config.models_directory}[/cyan]")
    console.print(f"📦 Max models in memory: [cyan]{config.max_models_in_memory}[/cyan]")
    console.print(f"🔧 MLX device: [cyan]{config.mlx_device}[/cyan]")
    
    # Loaded models
    loaded_models = model_manager.get_loaded_models()
    if loaded_models:
        console.print(f"\n📦 Loaded models ({len(loaded_models)}):")
        for model_name in loaded_models:
            console.print(f"   • [green]{model_name}[/green]")
    else:
        console.print(f"\n📦 Loaded models: [dim](none)[/dim]")
    
    # Memory usage
    memory_usage = model_manager.get_memory_usage()
    total_memory = model_manager.get_total_memory_usage()
    console.print(f"💾 Memory usage: [cyan]{total_memory:.2f} MB[/cyan] total")
    
    # Cache information
    cache_stats = model_cache.get_cache_stats()
    console.print(f"🗄️  Cache: [cyan]{cache_stats['current_models']}[/cyan] models, [cyan]{cache_stats['hit_rate']:.1%}[/cyan] hit rate")
    if cache_stats['memory_pressure']:
        console.print(f"⚠️  Memory pressure detected")
    
    if memory_usage:
        for model_name, memory in memory_usage.items():
            console.print(f"   • {model_name}: [cyan]{memory:.2f} MB[/cyan]")
    
    # Available models
    available_models = model_manager.list_available_models()
    console.print(f"📁 Available models: [cyan]{len(available_models)}[/cyan]")


@cli.command()
@click.pass_context
def list(ctx):
    """List all available models with validation status."""
    print_separator("AVAILABLE MODELS")
    
    available_models = model_manager.list_available_models()
    if not available_models:
        console.print("No models found in the models directory.")
        return
    
    # Create table
    table = Table(title="Available Models")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Status", style="green")
    table.add_column("Type", style="yellow")
    table.add_column("Parameters", style="magenta", justify="right")
    table.add_column("Context", style="blue", justify="right")
    
    for model_name in available_models:
        validation_result = model_manager.validate_model(model_name)
        
        if validation_result.is_valid:
            status = "✅ Valid"
            model_type = validation_result.metadata.model_type if validation_result.metadata else "unknown"
            parameters = f"{validation_result.metadata.parameters:,}" if validation_result.metadata else "0"
            context = f"{validation_result.metadata.context_length:,}" if validation_result.metadata else "0"
        else:
            status = "❌ Invalid"
            model_type = "unknown"
            parameters = "0"
            context = "0"
        
        # Check if loaded
        if model_manager.is_model_loaded(model_name):
            status += " [LOADED]"
        
        table.add_row(model_name, status, model_type, parameters, context)
    
    console.print(table)


@cli.command()
@click.argument('model_name')
@click.pass_context
def validate(ctx, model_name: str):
    """Validate a specific model."""
    print_separator(f"VALIDATING MODEL: {model_name}")
    
    validation_result = model_manager.validate_model(model_name)
    
    if validation_result.is_valid:
        console.print(f"✅ Model '[cyan]{model_name}[/cyan]' is valid!")
        
        if validation_result.metadata:
            console.print(f"📊 Model type: [yellow]{validation_result.metadata.model_type}[/yellow]")
            console.print(f"🔢 Parameters: [magenta]{validation_result.metadata.parameters:,}[/magenta]")
            console.print(f"📏 Context length: [blue]{validation_result.metadata.context_length:,}[/blue]")
            console.print(f"📁 Path: [cyan]{validation_result.metadata.path}[/cyan]")
        
        if validation_result.warnings:
            console.print(f"\n⚠️  Warnings:")
            for warning in validation_result.warnings:
                console.print(f"   • [yellow]{warning}[/yellow]")
    else:
        console.print(f"❌ Model '[cyan]{model_name}[/cyan]' is invalid:")
        for error in validation_result.validation_errors:
            console.print(f"   • [red]{error}[/red]")


@cli.command()
@click.argument('model_name', required=False)
@click.option('--interactive', '-i', is_flag=True, help='Interactive model selection')
@click.option('--directory', '-d', type=click.Path(exists=True), help='Change models directory')
@click.pass_context
def load(ctx, model_name: Optional[str], interactive: bool, directory: Optional[str]):
    """Load a model into memory with interactive selection."""
    
    # Handle directory change
    if directory:
        console.print(f"📁 Changing models directory to: [cyan]{directory}[/cyan]")
        config_manager = ConfigManager()
        config = config_manager.get_model_config()
        config.models_directory = directory
        # Note: This is a temporary change for this session
        console.print(f"✅ Directory changed. Use 'list' to see available models.")
        return
    
    # If no model name provided or interactive mode, show selection
    if not model_name or interactive:
        print_separator("MODEL SELECTION")
        
        available_models = model_manager.list_available_models()
        if not available_models:
            console.print("❌ No models found in the current directory.")
            console.print(f"📁 Current directory: [cyan]{model_manager.models_directory}[/cyan]")
            console.print("💡 Use 'load --directory <path>' to change the models directory.")
            return
        
        # Show current directory
        console.print(f"📁 Current models directory: [cyan]{model_manager.models_directory}[/cyan]")
        console.print(f"📋 Found [green]{len(available_models)}[/green] models:\n")
        
        # Create selection table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("#", style="dim", width=3)
        table.add_column("Model Name", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Type", style="yellow")
        table.add_column("Parameters", style="magenta")
        table.add_column("Context", style="blue")
        
        for i, model_name in enumerate(available_models, 1):
            # Validate model
            validation_result = model_manager.validate_model(model_name)
            
            if validation_result.is_valid:
                status = "✅ Valid"
                model_type = validation_result.metadata.model_type if validation_result.metadata else "unknown"
                parameters = f"{validation_result.metadata.parameters:,}" if validation_result.metadata and validation_result.metadata.parameters > 0 else "0"
                context = f"{validation_result.metadata.context_length:,}" if validation_result.metadata else "0"
            else:
                status = "❌ Invalid"
                model_type = "unknown"
                parameters = "0"
                context = "0"
            
            # Check if loaded
            if model_manager.is_model_loaded(model_name):
                status += " [LOADED]"
            
            table.add_row(str(i), model_name, status, model_type, parameters, context)
        
        console.print(table)
        
        # Interactive selection
        if interactive or not model_name:
            console.print("\n🔢 Enter the number of the model to load (or 'q' to quit):")
            
            while True:
                try:
                    choice = Prompt.ask("[bold cyan]Selection>[/bold cyan]").strip()
                    
                    if choice.lower() in ['q', 'quit', 'exit']:
                        console.print("👋 Cancelled.")
                        return
                    
                    choice_num = int(choice)
                    if 1 <= choice_num <= len(available_models):
                        model_name = available_models[choice_num - 1]
                        break
                    else:
                        console.print(f"❌ Please enter a number between 1 and {len(available_models)}")
                except ValueError:
                    console.print("❌ Please enter a valid number")
                except KeyboardInterrupt:
                    console.print("\n👋 Cancelled.")
                    return
    
    # Now load the selected model
    print_separator(f"LOADING MODEL: {model_name}")
    
    # Check if already loaded
    if model_manager.is_model_loaded(model_name):
        console.print(f"✅ Model '[cyan]{model_name}[/cyan]' is already loaded")
        return
    
    # Validate first
    validation_result = model_manager.validate_model(model_name)
    if not validation_result.is_valid:
        console.print(f"❌ Cannot load invalid model:")
        for error in validation_result.validation_errors:
            console.print(f"   • [red]{error}[/red]")
        return
    
    # Load the model with progress indicator
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task(f"Loading {model_name}...", total=None)
        
        load_result = model_manager.load_model(model_name)
        
        if load_result.success:
            progress.update(task, description=f"✅ {model_name} loaded successfully!")
            console.print(f"\n⏱️  Load time: [cyan]{load_result.load_time_seconds:.2f}s[/cyan]")
            console.print(f"💾 Memory usage: [cyan]{load_result.memory_usage_mb:.2f} MB[/cyan]")
            
            if load_result.model_instance:
                console.print(f"📊 Model type: [yellow]{load_result.model_instance.metadata.model_type}[/yellow]")
                console.print(f"🔢 Parameters: [magenta]{load_result.model_instance.metadata.parameters:,}[/magenta]")
        else:
            progress.update(task, description=f"❌ Failed to load {model_name}")
            console.print(f"\n❌ Failed to load model: [red]{load_result.error_message}[/red]")


@cli.command()
@click.argument('model_name')
@click.pass_context
def unload(ctx, model_name: str):
    """Unload a specific model from memory."""
    print_separator(f"UNLOADING MODEL: {model_name}")
    
    if not model_manager.is_model_loaded(model_name):
        console.print(f"❌ Model '[cyan]{model_name}[/cyan]' is not loaded")
        return
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task(f"Unloading {model_name}...", total=None)
        
        unload_result = model_manager.unload_model(model_name)
        
        if unload_result.success:
            progress.update(task, description=f"✅ {model_name} unloaded successfully!")
            console.print(f"\n💾 Memory freed: [cyan]{unload_result.memory_freed_mb:.2f} MB[/cyan]")
            console.print(f"⏱️  Unload time: [cyan]{unload_result.unload_time_seconds:.2f}s[/cyan]")
        else:
            progress.update(task, description=f"❌ Failed to unload {model_name}")
            console.print(f"\n❌ Failed to unload model: [red]{unload_result.error_message}[/red]")


@cli.command()
@click.pass_context
def stats(ctx):
    """Show model manager statistics."""
    print_separator("STATISTICS")
    
    stats = model_manager.get_statistics()
    
    # Create table
    table = Table(title="Model Manager Statistics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")
    
    table.add_row("Loaded models", str(stats['loaded_models_count']))
    table.add_row("Available models", str(stats['total_models_available']))
    table.add_row("Total memory usage", f"{stats['total_memory_usage_mb']:.2f} MB")
    table.add_row("Load operations", str(stats['load_count']))
    table.add_row("Unload operations", str(stats['unload_count']))
    table.add_row("Average load time", f"{stats['average_load_time']:.2f}s")
    table.add_row("Average unload time", f"{stats['average_unload_time']:.2f}s")
    table.add_row("Max models in memory", str(stats['max_models_in_memory']))
    
    console.print(table)


@cli.command()
@click.pass_context
def security(ctx):
    """Show security information and Fickling status."""
    console.print("\n[bold blue]🔒 Security Information[/bold blue]")
    
    # Get Fickling info
    fickling_info = security_guard.get_fickling_info()
    
    table = Table(title="Fickling Security Status")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Available", "✅ Yes" if fickling_info["available"] else "❌ No")
    table.add_row("Enabled", "✅ Yes" if fickling_info["enabled"] else "❌ No")
    table.add_row("Hooks Activated", "✅ Yes" if fickling_info["hooks_activated"] else "❌ No")
    table.add_row("Version", fickling_info.get("version", "Unknown"))
    table.add_row("Functional", "✅ Yes" if fickling_info.get("functional", False) else "❌ No")
    
    console.print(table)
    
    if fickling_info.get("error"):
        console.print(f"[red]Error: {fickling_info['error']}[/red]")
    
    if fickling_info.get("safe_imports"):
        console.print(f"\n[bold]Safe ML Imports:[/bold] {len(fickling_info['safe_imports'])} allowed")
        for imp in fickling_info["safe_imports"][:10]:  # Show first 10
            console.print(f"  • {imp}")
        if len(fickling_info["safe_imports"]) > 10:
            console.print(f"  ... and {len(fickling_info['safe_imports']) - 10} more")


@cli.command()
@click.argument('file_path', required=False)
@click.option('--interactive', '-i', is_flag=True, help='Interactive file selection')
@click.option('--directory', '-d', type=click.Path(exists=True), help='Directory to search for files')
@click.pass_context
def analyze(ctx, file_path: Optional[str], interactive: bool, directory: Optional[str]):
    """Analyze a file for security issues using Fickling."""
    
    # Handle interactive mode or no file path
    if interactive or not file_path:
        file_path = _select_file_interactive(directory, "analyze")
        if not file_path:
            return
    
    console.print(f"\n[bold blue]🔍 Security Analysis: {file_path}[/bold blue]")
    
    result = security_guard.analyze_file_safety(file_path)
    
    table = Table(title="Security Analysis Results")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("File Path", result.file_path)
    table.add_row("Is Safe", "✅ Yes" if result.is_safe else "❌ No")
    table.add_row("Severity", result.severity)
    table.add_row("Fickling Version", result.fickling_version or "Unknown")
    table.add_row("Timestamp", result.timestamp.strftime("%Y-%m-%d %H:%M:%S"))
    
    console.print(table)
    
    if result.analysis:
        console.print(f"\n[bold]Analysis:[/bold] {result.analysis}")
    
    if result.warnings:
        console.print(f"\n[bold yellow]Warnings:[/bold yellow]")
        for warning in result.warnings:
            console.print(f"  • {warning}")
    
    if result.detailed_results:
        console.print(f"\n[bold]Detailed Results:[/bold]")
        for key, value in result.detailed_results.items():
            console.print(f"  • {key}: {value}")


@cli.command()
@click.argument('file_path', required=False)
@click.option('--interactive', '-i', is_flag=True, help='Interactive file selection')
@click.option('--directory', '-d', type=click.Path(exists=True), help='Directory to search for files')
@click.pass_context
def decompile(ctx, file_path: Optional[str], interactive: bool, directory: Optional[str]):
    """Decompile a pickle file to Python code for analysis."""
    
    # Handle interactive mode or no file path
    if interactive or not file_path:
        file_path = _select_file_interactive(directory, "decompile")
        if not file_path:
            return
    
    console.print(f"\n[bold blue]🔧 Pickle Decompilation: {file_path}[/bold blue]")
    
    result = security_guard.decompile_pickle_file(file_path)
    
    if result.success:
        console.print(f"[green]✅ Decompilation successful[/green]")
        console.print(f"[bold]Python Code:[/bold]")
        console.print(Panel(result.python_code, title="Decompiled Python Code", border_style="green"))
        
        if result.ast_dump:
            console.print(f"\n[bold]AST Dump:[/bold]")
            console.print(Panel(result.ast_dump, title="AST Structure", border_style="blue"))
    else:
        console.print(f"[red]❌ Decompilation failed: {result.error_message}[/red]")


@cli.command()
@click.argument('model_name')
@click.pass_context
def analyze_model(ctx, model_name: str):
    """Analyze a model directory for security issues."""
    console.print(f"\n[bold blue]🔍 Model Security Analysis: {model_name}[/bold blue]")
    
    model_path = os.path.join(model_manager.models_directory, model_name)
    
    if not os.path.exists(model_path):
        console.print(f"[red]❌ Model directory not found: {model_path}[/red]")
        return
    
    results = security_guard.analyze_model_directory(model_path)
    
    if not results:
        console.print("[yellow]⚠️  No pickle files found in model directory[/yellow]")
        return
    
    console.print(f"[bold]Found {len(results)} pickle files to analyze:[/bold]")
    
    for file_path, result in results.items():
        status = "✅ Safe" if result.is_safe else "❌ Unsafe"
        console.print(f"\n[bold]{os.path.basename(file_path)}:[/bold] {status}")
        console.print(f"  Severity: {result.severity}")
        if result.analysis:
            console.print(f"  Analysis: {result.analysis}")
    
    # Summary
    safe_count = sum(1 for r in results.values() if r.is_safe)
    unsafe_count = len(results) - safe_count
    
    console.print(f"\n[bold]Summary:[/bold] {safe_count} safe, {unsafe_count} unsafe files")


@cli.command()
@click.pass_context
def cache(ctx):
    """Show cache information and statistics."""
    print_separator("CACHE INFORMATION")
    
    cache_info = model_cache.get_cache_info()
    cache_stats = cache_info["cache_stats"]
    
    # Cache statistics
    console.print(f"📊 Cache Statistics:")
    console.print(f"   • Current models: [cyan]{cache_stats['current_models']}[/cyan]")
    console.print(f"   • Max models: [cyan]{cache_stats['max_models']}[/cyan]")
    console.print(f"   • Memory usage: [cyan]{cache_stats['current_memory_mb']:.2f} MB[/cyan]")
    console.print(f"   • Max memory: [cyan]{cache_stats['max_memory_mb']:.2f} MB[/cyan]")
    console.print(f"   • Hit rate: [cyan]{cache_stats['hit_rate']:.1%}[/cyan]")
    console.print(f"   • Hits: [cyan]{cache_stats['hits']}[/cyan]")
    console.print(f"   • Misses: [cyan]{cache_stats['misses']}[/cyan]")
    console.print(f"   • Evictions: [cyan]{cache_stats['evictions']}[/cyan]")
    console.print(f"   • Loads: [cyan]{cache_stats['loads']}[/cyan]")
    
    # Memory pressure status
    if cache_info["memory_pressure"]:
        console.print(f"\n⚠️  [yellow]Memory pressure detected![/yellow]")
    else:
        console.print(f"\n✅ [green]Memory usage within limits[/green]")
    
    # Cached models
    if cache_info["model_info"]:
        console.print(f"\n📦 Cached Models:")
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Model", style="cyan")
        table.add_column("Memory (MB)", style="green")
        table.add_column("Access Count", style="yellow")
        table.add_column("Last Accessed", style="dim")
        
        for model_info in cache_info["model_info"]:
            last_accessed = model_info.get("last_accessed", "Unknown")
            if last_accessed != "Unknown":
                last_accessed = last_accessed.split("T")[1].split(".")[0]  # Just time part
            
            table.add_row(
                model_info["model_name"],
                f"{model_info['memory_usage_mb']:.2f}",
                str(model_info["access_count"]),
                last_accessed
            )
        
        console.print(table)
    else:
        console.print(f"\n📦 Cached models: [dim](none)[/dim]")


@cli.command()
@click.pass_context
def config(ctx):
    """Show current configuration."""
    print_separator("CONFIGURATION")
    
    config = config_manager.get_model_config()
    
    # Create table
    table = Table(title="Model Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Models directory", config.models_directory)
    table.add_row("Max models in memory", str(config.max_models_in_memory))
    table.add_row("Cache timeout", f"{config.model_cache_timeout_minutes} minutes")
    table.add_row("MLX device", config.mlx_device)
    table.add_row("MLX dtype", config.mlx_dtype)
    table.add_row("Memory monitoring", "enabled" if config.enable_memory_monitoring else "disabled")
    table.add_row("Token tracking", "enabled" if config.enable_token_tracking else "disabled")
    
    console.print(table)
    
    # Validate configuration
    errors = config_manager.validate_config()
    if errors:
        console.print(f"\n❌ Configuration errors: [red]{errors}[/red]")
    else:
        console.print(f"\n✅ Configuration is valid")


@cli.command()
@click.argument('message', required=False)
@click.option('--model', '-m', help='Model to use for chat')
@click.option('--interactive', '-i', is_flag=True, help='Start interactive chat mode')
@click.pass_context
def chat(ctx, message: Optional[str], model: Optional[str], interactive: bool):
    """Chat with a loaded model and see performance metrics."""
    print_separator("CHAT")
    
    # Check if any model is loaded
    loaded_models = model_manager.get_loaded_models()
    if not loaded_models:
        console.print("❌ No models loaded. Please load a model first with 'load <model_name>'")
        return
    
    # Determine which model to use
    if model:
        if model not in loaded_models:
            console.print(f"❌ Model '{model}' is not loaded. Available: {', '.join(loaded_models)}")
            return
        model_name = model
    else:
        model_name = loaded_models[0]
        if len(loaded_models) > 1:
            console.print(f"⚠️  Multiple models loaded. Using: [cyan]{model_name}[/cyan]")
            console.print(f"   Available: {', '.join(loaded_models)}")
    
    if interactive:
        # Start interactive mode
        show_repl_chat_interactive()
    elif message:
        # Send single message
        show_repl_chat(message)
    else:
        console.print("❌ Please provide a message or use --interactive flag")
        console.print("Example: chat 'Hello, how are you?'")
        console.print("Example: chat --interactive")


@cli.command()
@click.pass_context
def repl(ctx):
    """Start an interactive REPL for model management."""
    print_separator("INTERACTIVE REPL")
    console.print("Welcome to the MLX OpenAI API Server REPL!")
    console.print("Type 'help' for available commands, 'quit' to exit.\n")
    
    while True:
        try:
            # Get command from user
            command = Prompt.ask("[bold cyan]mlx-server>[/bold cyan]").strip()
            
            if not command:
                continue
            
            # Parse command
            parts = command.split()
            cmd = parts[0].lower()
            args = parts[1:]
            
            # Handle commands
            if cmd in ['quit', 'exit', 'q']:
                console.print("👋 Goodbye!")
                break
            elif cmd == 'help':
                show_repl_help()
            elif cmd == 'status':
                show_repl_status()
            elif cmd == 'list':
                show_repl_list()
            elif cmd == 'load':
                if args:
                    show_repl_load(args[0])
                else:
                    show_repl_load("")  # Empty string triggers interactive mode
            elif cmd == 'unload':
                if args:
                    show_repl_unload(args[0])
                else:
                    console.print("❌ Please specify a model name: unload <model_name>")
            elif cmd == 'validate':
                if args:
                    show_repl_validate(args[0])
                else:
                    console.print("❌ Please specify a model name: validate <model_name>")
            elif cmd == 'stats':
                show_repl_stats()
            elif cmd == 'config':
                show_repl_config()
            elif cmd == 'cache':
                show_repl_cache()
            elif cmd == 'security':
                show_repl_security()
            elif cmd == 'analyze':
                if args:
                    show_repl_analyze(' '.join(args))
                else:
                    show_repl_analyze("")  # Empty string triggers interactive mode
            elif cmd == 'decompile':
                if args:
                    show_repl_decompile(' '.join(args))
                else:
                    show_repl_decompile("")  # Empty string triggers interactive mode
            elif cmd == 'analyze-model':
                if args:
                    show_repl_analyze_model(' '.join(args))
                else:
                    console.print("❌ Please specify a model name: analyze-model <model_name>")
            elif cmd == 'chat':
                if args:
                    show_repl_chat(' '.join(args))
                else:
                    show_repl_chat_interactive()
            elif cmd == 'clear':
                console.clear()
            else:
                console.print(f"❌ Unknown command: {cmd}")
                console.print("Type 'help' for available commands.")
                
        except KeyboardInterrupt:
            console.print("\n👋 Goodbye!")
            break
        except Exception as e:
            console.print(f"❌ Error: {e}")


def show_repl_help():
    """Show help for REPL commands."""
    help_text = """
[bold]Available Commands:[/bold]

[cyan]help[/cyan]           - Show this help message
[cyan]status[/cyan]        - Show current server status
[cyan]list[/cyan]          - List all available models
[cyan]load <model>[/cyan]  - Load a model into memory
[cyan]load[/cyan]           - Interactive model selection
[cyan]unload <model>[/cyan] - Unload a model from memory
[cyan]validate <model>[/cyan] - Validate a specific model
[cyan]stats[/cyan]         - Show model manager statistics
[cyan]config[/cyan]        - Show current configuration
[cyan]cache[/cyan]         - Show cache information
[cyan]security[/cyan]      - Show security information
[cyan]analyze <file>[/cyan] - Analyze file for security issues
[cyan]analyze[/cyan] - Interactive file selection for analysis
[cyan]decompile <file>[/cyan] - Decompile pickle file to Python code
[cyan]decompile[/cyan] - Interactive file selection for decompilation
[cyan]analyze-model <model>[/cyan] - Analyze model directory for security issues
[cyan]chat <message>[/cyan] - Send a message to loaded model
[cyan]chat[/cyan]          - Interactive chat mode
[cyan]clear[/cyan]         - Clear the screen
[cyan]quit[/cyan]          - Exit the REPL

[bold]Examples:[/bold]
  load WhiteRabbitNeo-V3-7B
  validate GLM-4.5-4bit
  unload WhiteRabbitNeo-V3-7B
  chat "Hello, how are you?"
  chat
"""
    console.print(Panel(help_text, title="REPL Help", border_style="blue"))


def show_repl_status():
    """Show status in REPL mode."""
    loaded_models = model_manager.get_loaded_models()
    total_memory = model_manager.get_total_memory_usage()
    
    console.print(f"📦 Loaded models: [cyan]{len(loaded_models)}[/cyan]")
    if loaded_models:
        for model in loaded_models:
            console.print(f"   • [green]{model}[/green]")
    
    console.print(f"💾 Memory usage: [cyan]{total_memory:.2f} MB[/cyan]")


def show_repl_list():
    """Show model list in REPL mode."""
    available_models = model_manager.list_available_models()
    
    for model_name in available_models:
        validation_result = model_manager.validate_model(model_name)
        is_loaded = model_manager.is_model_loaded(model_name)
        
        if validation_result.is_valid:
            status = "✅"
            if is_loaded:
                status += " [LOADED]"
        else:
            status = "❌"
        
        console.print(f"{status} [cyan]{model_name}[/cyan]")


def show_repl_load(model_name: str):
    """Load model in REPL mode."""
    if not model_name:
        # Interactive mode - show available models
        available_models = model_manager.list_available_models()
        if not available_models:
            console.print("❌ No models found in the current directory.")
            console.print(f"📁 Current directory: [cyan]{model_manager.models_directory}[/cyan]")
            return
        
        # Show current directory
        console.print(f"📁 Current models directory: [cyan]{model_manager.models_directory}[/cyan]")
        console.print(f"📋 Found [green]{len(available_models)}[/green] models:\n")
        
        # Create selection table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("#", style="dim", width=3)
        table.add_column("Model Name", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Type", style="yellow")
        table.add_column("Parameters", style="magenta")
        table.add_column("Context", style="blue")
        
        for i, model_name in enumerate(available_models, 1):
            # Validate model
            validation_result = model_manager.validate_model(model_name)
            
            if validation_result.is_valid:
                status = "✅ Valid"
                model_type = validation_result.metadata.model_type if validation_result.metadata else "unknown"
                parameters = f"{validation_result.metadata.parameters:,}" if validation_result.metadata and validation_result.metadata.parameters > 0 else "0"
                context = f"{validation_result.metadata.context_length:,}" if validation_result.metadata else "0"
            else:
                status = "❌ Invalid"
                model_type = "unknown"
                parameters = "0"
                context = "0"
            
            # Check if loaded
            if model_manager.is_model_loaded(model_name):
                status += " [LOADED]"
            
            table.add_row(str(i), model_name, status, model_type, parameters, context)
        
        console.print(table)
        
        # Interactive selection
        console.print("\n🔢 Enter the number of the model to load (or 'q' to quit):")
        
        try:
            choice = Prompt.ask("[bold cyan]Selection>[/bold cyan]").strip()
            
            if choice.lower() in ['q', 'quit', 'exit']:
                console.print("👋 Cancelled.")
                return
            
            choice_num = int(choice)
            if 1 <= choice_num <= len(available_models):
                model_name = available_models[choice_num - 1]
            else:
                console.print(f"❌ Please enter a number between 1 and {len(available_models)}")
                return
        except ValueError:
            console.print("❌ Please enter a valid number")
            return
        except KeyboardInterrupt:
            console.print("\n👋 Cancelled.")
            return
    
    # Now load the selected model
    if model_manager.is_model_loaded(model_name):
        console.print(f"✅ Model '[cyan]{model_name}[/cyan]' is already loaded")
        return
    
    console.print(f"🔄 Loading [cyan]{model_name}[/cyan]...")
    load_result = model_manager.load_model(model_name)
    
    if load_result.success:
        console.print(f"✅ Loaded successfully! ({load_result.memory_usage_mb:.2f} MB)")
    else:
        console.print(f"❌ Failed: {load_result.error_message}")


def show_repl_unload(model_name: str):
    """Unload model in REPL mode."""
    if not model_manager.is_model_loaded(model_name):
        console.print(f"❌ Model '[cyan]{model_name}[/cyan]' is not loaded")
        return
    
    console.print(f"🔄 Unloading [cyan]{model_name}[/cyan]...")
    unload_result = model_manager.unload_model(model_name)
    
    if unload_result.success:
        console.print(f"✅ Unloaded successfully! (Freed {unload_result.memory_freed_mb:.2f} MB)")
    else:
        console.print(f"❌ Failed: {unload_result.error_message}")


def show_repl_validate(model_name: str):
    """Validate model in REPL mode."""
    validation_result = model_manager.validate_model(model_name)
    
    if validation_result.is_valid:
        console.print(f"✅ [cyan]{model_name}[/cyan] is valid")
        if validation_result.metadata:
            console.print(f"   📊 {validation_result.metadata.parameters:,} parameters")
            console.print(f"   📏 {validation_result.metadata.context_length:,} context")
    else:
        console.print(f"❌ [cyan]{model_name}[/cyan] is invalid")
        for error in validation_result.validation_errors:
            console.print(f"   • [red]{error}[/red]")


def show_repl_stats():
    """Show stats in REPL mode."""
    stats = model_manager.get_statistics()
    console.print(f"📊 Loaded: {stats['loaded_models_count']}, Available: {stats['total_models_available']}")
    console.print(f"💾 Memory: {stats['total_memory_usage_mb']:.2f} MB")
    console.print(f"⏱️  Load ops: {stats['load_count']}, Unload ops: {stats['unload_count']}")


def show_repl_config():
    """Show config in REPL mode."""
    config = config_manager.get_model_config()
    console.print(f"📁 Models: {config.models_directory}")
    console.print(f"📦 Max in memory: {config.max_models_in_memory}")
    console.print(f"🔧 Device: {config.mlx_device}")


def show_repl_cache():
    """Show cache info in REPL mode."""
    cache_stats = model_cache.get_cache_stats()
    console.print(f"🗄️  Cache: {cache_stats['current_models']}/{cache_stats['max_models']} models")
    console.print(f"💾 Memory: {cache_stats['current_memory_mb']:.2f}/{cache_stats['max_memory_mb']:.2f} MB")
    console.print(f"📊 Hit rate: {cache_stats['hit_rate']:.1%}")


def show_repl_security():
    """Show security information in REPL mode."""
    fickling_info = security_guard.get_fickling_info()
    
    console.print(f"🔒 Fickling: [cyan]{'✅ Available' if fickling_info['available'] else '❌ Not Available'}[/cyan]")
    console.print(f"🛡️  Enabled: [cyan]{'✅ Yes' if fickling_info['enabled'] else '❌ No'}[/cyan]")
    console.print(f"🔗 Hooks: [cyan]{'✅ Active' if fickling_info['hooks_activated'] else '❌ Inactive'}[/cyan]")
    console.print(f"📦 Version: [cyan]{fickling_info.get('version', 'Unknown')}[/cyan]")


def show_repl_analyze(file_path: str):
    """Analyze file for security issues in REPL mode."""
    # Handle interactive mode
    if not file_path:
        file_path = _select_file_interactive(None, "analyze")
        if not file_path:
            return
    
    if not os.path.exists(file_path):
        console.print(f"[red]❌ File not found: {file_path}[/red]")
        return
    
    result = security_guard.analyze_file_safety(file_path)
    
    status = "✅ Safe" if result.is_safe else "❌ Unsafe"
    console.print(f"🔍 {os.path.basename(file_path)}: [cyan]{status}[/cyan]")
    console.print(f"   Severity: [cyan]{result.severity}[/cyan]")
    if result.analysis:
        console.print(f"   Analysis: [dim]{result.analysis}[/dim]")


def show_repl_decompile(file_path: str):
    """Decompile pickle file in REPL mode."""
    # Handle interactive mode
    if not file_path:
        file_path = _select_file_interactive(None, "decompile")
        if not file_path:
            return
    
    if not os.path.exists(file_path):
        console.print(f"[red]❌ File not found: {file_path}[/red]")
        return
    
    result = security_guard.decompile_pickle_file(file_path)
    
    if result.success:
        console.print(f"🔧 {os.path.basename(file_path)}: [green]✅ Decompiled[/green]")
        console.print(f"   Python code length: [cyan]{len(result.python_code)}[/cyan] characters")
    else:
        console.print(f"🔧 {os.path.basename(file_path)}: [red]❌ Failed[/red]")
        console.print(f"   Error: [red]{result.error_message}[/red]")


def show_repl_analyze_model(model_name: str):
    """Analyze model directory for security issues in REPL mode."""
    model_path = os.path.join(model_manager.models_directory, model_name)
    
    if not os.path.exists(model_path):
        console.print(f"[red]❌ Model not found: {model_name}[/red]")
        return
    
    results = security_guard.analyze_model_directory(model_path)
    
    if not results:
        console.print(f"🔍 {model_name}: [yellow]⚠️  No pickle files found[/yellow]")
        return
    
    safe_count = sum(1 for r in results.values() if r.is_safe)
    unsafe_count = len(results) - safe_count
    
    console.print(f"🔍 {model_name}: [cyan]{len(results)}[/cyan] files analyzed")
    console.print(f"   Safe: [green]{safe_count}[/green], Unsafe: [red]{unsafe_count}[/red]")
    
    for file_path, result in results.items():
        if not result.is_safe:
            console.print(f"   ❌ {os.path.basename(file_path)}: {result.severity}")


def show_repl_chat(message: str):
    """Send a message to the loaded model and show performance metrics."""
    # Check if any model is loaded
    loaded_models = model_manager.get_loaded_models()
    if not loaded_models:
        console.print("❌ No models loaded. Please load a model first with 'load <model_name>'")
        return
    
    # Use the first loaded model
    model_name = loaded_models[0]
    if len(loaded_models) > 1:
        console.print(f"⚠️  Multiple models loaded. Using: [cyan]{model_name}[/cyan]")
    
    # Generate request ID
    request_id = str(uuid.uuid4())
    
    # Start tracking
    start_time = time.time()
    token_tracker.start_request(request_id, model_name, "chat_completion")
    api_logger.log_request_start(request_id, model_name, "chat_completion")
    
    console.print(f"\n🤖 [bold cyan]Chat with {model_name}[/bold cyan]")
    console.print(f"💬 [bold]You:[/bold] {message}")
    console.print(f"🔄 [dim]Generating response...[/dim]")
    
    try:
        # Get model instance
        model_instance = model_manager.get_model(model_name)
        if not model_instance:
            raise Exception("Failed to get model instance")
        
        model = model_instance.model
        tokenizer = model_instance.tokenizer
        
        # Count input tokens
        input_tokens = token_tracker.count_tokens(message, model_name)
        
        # Generate response with reasonable defaults
        generation_start = time.time()
        
        # Create sampler with temperature and top_p
        sampler = make_sampler(temp=0.7, top_p=0.9)
        
        response_tokens = generate(
            model, 
            tokenizer, 
            message, 
            verbose=False,
            max_tokens=100000,  # Very large default for comprehensive responses
            sampler=sampler
        )
        generation_end = time.time()
        
        # Convert tokens to text
        if hasattr(response_tokens, '__iter__') and not isinstance(response_tokens, str):
            response_text = tokenizer.decode(response_tokens)
        else:
            response_text = str(response_tokens)
        
        # Count output tokens
        output_tokens = token_tracker.count_tokens(response_text, model_name)
        
        # Calculate metrics
        total_time = time.time() - start_time
        generation_time = generation_end - generation_start
        time_to_first_response = generation_time
        
        # Calculate tokens per second
        tokens_per_second = output_tokens / generation_time if generation_time > 0 else 0
        
        # Get memory usage
        all_memory_usage = model_manager.get_memory_usage()
        memory_usage = all_memory_usage.get(model_name, 0.0)
        memory_stats = memory_monitor.get_model_memory(model_name)
        memory_peak = memory_stats.get("peak_memory_mb", 0.0) if memory_stats else 0.0
        
        # Create token usage object
        token_usage = TokenUsage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens
        )
        
        # Complete tracking
        token_tracker.complete_request(
            request_id=request_id,
            token_usage=token_usage,
            memory_usage_mb=memory_usage,
            response_size_bytes=len(response_text.encode('utf-8')),
            request_size_bytes=len(message.encode('utf-8'))
        )
        
        api_logger.log_request_complete(
            request_id=request_id,
            token_usage=token_usage,
            memory_usage_mb=memory_usage,
            response_size_bytes=len(response_text.encode('utf-8')),
            duration_ms=total_time * 1000
        )
        
        # Display response
        console.print(f"\n🤖 [bold green]Assistant:[/bold green] {response_text}")
        
        # Display performance metrics
        console.print(f"\n📊 [bold]Performance Metrics:[/bold]")
        metrics_table = Table(show_header=False, box=None)
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Value", style="green")
        
        metrics_table.add_row("Time to first response", f"{time_to_first_response:.3f}s")
        metrics_table.add_row("Total time", f"{total_time:.3f}s")
        metrics_table.add_row("Tokens per second", f"{tokens_per_second:.1f}")
        metrics_table.add_row("Input tokens", str(input_tokens))
        metrics_table.add_row("Output tokens", str(output_tokens))
        metrics_table.add_row("Total tokens", str(token_usage.total_tokens))
        metrics_table.add_row("Memory usage", f"{memory_usage:.2f} MB")
        metrics_table.add_row("Memory peak", f"{memory_peak:.2f} MB")
        
        console.print(metrics_table)
        
    except Exception as e:
        # Log error
        error_msg = f"Chat generation failed: {str(e)}"
        token_tracker.fail_request(request_id, error_msg)
        api_logger.log_request_error(request_id, error_msg, "chat_error")
        
        console.print(f"❌ [red]Error: {error_msg}[/red]")


def show_repl_chat_interactive():
    """Start interactive chat mode."""
    # Check if any model is loaded
    loaded_models = model_manager.get_loaded_models()
    if not loaded_models:
        console.print("❌ No models loaded. Please load a model first with 'load <model_name>'")
        return
    
    # Use the first loaded model
    model_name = loaded_models[0]
    if len(loaded_models) > 1:
        console.print(f"⚠️  Multiple models loaded. Using: [cyan]{model_name}[/cyan]")
    
    console.print(f"\n🤖 [bold cyan]Interactive Chat with {model_name}[/bold cyan]")
    console.print("💬 Type your messages. Type 'quit' or 'exit' to end the chat.\n")
    
    while True:
        try:
            # Get user input
            message = Prompt.ask("[bold cyan]You>[/bold cyan]").strip()
            
            if not message:
                continue
            
            if message.lower() in ['quit', 'exit', 'q']:
                console.print("👋 Ending chat session.")
                break
            
            # Send message to chat function
            show_repl_chat(message)
            console.print()  # Add spacing
            
        except KeyboardInterrupt:
            console.print("\n👋 Ending chat session.")
            break
        except Exception as e:
            console.print(f"❌ Error: {e}")


if __name__ == '__main__':
    cli() 