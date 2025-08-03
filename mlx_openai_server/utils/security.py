"""
Security utilities for the MLX OpenAI API server.

This module provides security guardrails for model loading, including
Fickling integration for pickle file safety analysis and malicious
file detection.
"""

import os
import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field
from datetime import datetime

try:
    import fickling
    from fickling.fickle import Pickled
    from fickling.pytorch import PyTorchModelWrapper
    FICKLING_AVAILABLE = True
except ImportError:
    FICKLING_AVAILABLE = False
    fickling = None
    Pickled = None
    PyTorchModelWrapper = None

logger = logging.getLogger(__name__)


@dataclass
class SecurityAnalysisResult:
    """Result of a security analysis on a file or model."""
    file_path: str
    is_safe: bool
    severity: str = "UNKNOWN"
    analysis: str = ""
    detailed_results: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    fickling_version: Optional[str] = None


@dataclass
class PickleDecompilationResult:
    """Result of pickle file decompilation."""
    file_path: str
    success: bool
    python_code: Optional[str] = None
    ast_dump: Optional[str] = None
    error_message: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


class SecurityGuard:
    """
    Security guardrail for model loading and file analysis.
    
    This class provides comprehensive security checks using Fickling
    to detect and prevent loading of malicious pickle files.
    """
    
    def __init__(self, enable_fickling: bool = True):
        """
        Initialize the security guard.
        
        Args:
            enable_fickling: Whether to enable Fickling security checks.
        """
        self.enable_fickling = enable_fickling and FICKLING_AVAILABLE
        self._fickling_activated = False
        
        if self.enable_fickling:
            logger.info("Fickling security guardrails enabled")
            self._activate_fickling_hooks()
        else:
            if not FICKLING_AVAILABLE:
                logger.warning("Fickling not available - security checks disabled")
            else:
                logger.info("Fickling security guardrails disabled by configuration")
    
    def _activate_fickling_hooks(self) -> None:
        """Activate Fickling security hooks."""
        if not self.enable_fickling or not FICKLING_AVAILABLE:
            return
        
        try:
            # Activate safe ML environment hooks
            fickling.hook.activate_safe_ml_environment()
            self._fickling_activated = True
            logger.info("Fickling security hooks activated")
        except Exception as e:
            logger.error(f"Failed to activate Fickling hooks: {e}")
            self._fickling_activated = False
    
    def _deactivate_fickling_hooks(self) -> None:
        """Deactivate Fickling security hooks."""
        if not FICKLING_AVAILABLE or not self._fickling_activated:
            return
        
        try:
            fickling.hook.deactivate_safe_ml_environment()
            self._fickling_activated = False
            logger.info("Fickling security hooks deactivated")
        except Exception as e:
            logger.error(f"Failed to deactivate Fickling hooks: {e}")
    
    def analyze_file_safety(self, file_path: Union[str, Path]) -> SecurityAnalysisResult:
        """
        Analyze the safety of a file using Fickling.
        
        Args:
            file_path: Path to the file to analyze.
            
        Returns:
            SecurityAnalysisResult containing safety analysis.
        """
        file_path = str(file_path)
        
        if not self.enable_fickling or not FICKLING_AVAILABLE:
            return SecurityAnalysisResult(
                file_path=file_path,
                is_safe=True,
                severity="UNKNOWN",
                analysis="Fickling not available - safety check skipped",
                fickling_version=None
            )
        
        try:
            # Check if file is likely safe
            is_likely_safe = fickling.is_likely_safe(file_path)
            
            if is_likely_safe:
                return SecurityAnalysisResult(
                    file_path=file_path,
                    is_safe=True,
                    severity="SAFE",
                    analysis="File passed Fickling safety checks",
                    fickling_version=getattr(fickling, '__version__', 'unknown')
                )
            
            # If not safe, get detailed analysis
            try:
                fickling.load(file_path)
                # If we get here, the file is actually safe
                return SecurityAnalysisResult(
                    file_path=file_path,
                    is_safe=True,
                    severity="SAFE",
                    analysis="File passed detailed Fickling analysis",
                    fickling_version=getattr(fickling, '__version__', 'unknown')
                )
            except fickling.UnsafeFileError as e:
                return SecurityAnalysisResult(
                    file_path=file_path,
                    is_safe=False,
                    severity=getattr(e.info, 'severity', 'MALICIOUS'),
                    analysis=getattr(e.info, 'analysis', str(e)),
                    detailed_results=getattr(e.info, 'detailed_results', {}),
                    fickling_version=getattr(fickling, '__version__', 'unknown')
                )
                
        except Exception as e:
            logger.error(f"Error analyzing file {file_path}: {e}")
            return SecurityAnalysisResult(
                file_path=file_path,
                is_safe=False,
                severity="ERROR",
                analysis=f"Error during analysis: {str(e)}",
                fickling_version=getattr(fickling, '__version__', 'unknown')
            )
    
    def analyze_model_directory(self, model_path: Union[str, Path]) -> Dict[str, SecurityAnalysisResult]:
        """
        Analyze all pickle files in a model directory.
        
        Args:
            model_path: Path to the model directory.
            
        Returns:
            Dictionary mapping file paths to security analysis results.
        """
        model_path = Path(model_path)
        results = {}
        
        if not model_path.exists() or not model_path.is_dir():
            logger.warning(f"Model directory does not exist: {model_path}")
            return results
        
        # Find all pickle files (exclude .safetensors as they're not pickle files)
        pickle_extensions = ['.pkl', '.pickle', '.pth', '.pt']
        
        for file_path in model_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in pickle_extensions:
                results[str(file_path)] = self.analyze_file_safety(file_path)
        
        return results
    
    def decompile_pickle_file(self, file_path: Union[str, Path]) -> PickleDecompilationResult:
        """
        Decompile a pickle file to Python code for analysis.
        
        Args:
            file_path: Path to the pickle file.
            
        Returns:
            PickleDecompilationResult containing decompiled code.
        """
        file_path = str(file_path)
        
        if not FICKLING_AVAILABLE:
            return PickleDecompilationResult(
                file_path=file_path,
                success=False,
                error_message="Fickling not available"
            )
        
        try:
            # Load the pickled object
            with open(file_path, 'rb') as f:
                pickled_data = f.read()
            
            # Decompile using Fickling
            fickled_object = Pickled.load(pickled_data)
            
            # Get Python code
            python_code = fickled_object.python()
            
            # Get AST dump
            import ast
            ast_dump = ast.dump(fickled_object.ast, indent=2)
            
            return PickleDecompilationResult(
                file_path=file_path,
                success=True,
                python_code=python_code,
                ast_dump=ast_dump
            )
            
        except Exception as e:
            logger.error(f"Error decompiling pickle file {file_path}: {e}")
            return PickleDecompilationResult(
                file_path=file_path,
                success=False,
                error_message=str(e)
            )
    
    def analyze_pytorch_model(self, model_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Analyze a PyTorch model file for security issues.
        
        Args:
            model_path: Path to the PyTorch model file.
            
        Returns:
            Dictionary containing PyTorch model analysis.
        """
        model_path = str(model_path)
        
        if not FICKLING_AVAILABLE:
            return {
                "error": "Fickling not available",
                "model_path": model_path
            }
        
        try:
            # Create PyTorch model wrapper
            pytorch_model = PyTorchModelWrapper(model_path)
            
            # Get model formats
            formats = pytorch_model.formats
            
            # Analyze pickle files within the model
            pickle_analyses = {}
            for pickle_file in pytorch_model.pickle_files:
                pickle_analyses[pickle_file] = self.analyze_file_safety(pickle_file)
            
            return {
                "model_path": model_path,
                "formats": formats,
                "pickle_files": list(pytorch_model.pickle_files),
                "pickle_analyses": pickle_analyses,
                "is_safe": all(analysis.is_safe for analysis in pickle_analyses.values())
            }
            
        except Exception as e:
            logger.error(f"Error analyzing PyTorch model {model_path}: {e}")
            return {
                "error": str(e),
                "model_path": model_path
            }
    
    def safe_pickle_load(self, file_path: Union[str, Path]) -> Any:
        """
        Safely load a pickle file with security checks.
        
        Args:
            file_path: Path to the pickle file.
            
        Returns:
            The loaded object if safe.
            
        Raises:
            fickling.UnsafeFileError: If the file is unsafe.
        """
        file_path = str(file_path)
        
        if not self.enable_fickling or not FICKLING_AVAILABLE:
            # Fall back to regular pickle loading
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        
        # Use Fickling's safe loading
        return fickling.load(file_path)
    
    def get_fickling_info(self) -> Dict[str, Any]:
        """Get information about Fickling installation and status."""
        info = {
            "available": FICKLING_AVAILABLE,
            "enabled": self.enable_fickling,
            "hooks_activated": self._fickling_activated,
            "version": getattr(fickling, '__version__', 'unknown') if FICKLING_AVAILABLE else None
        }
        
        if FICKLING_AVAILABLE:
            try:
                # Test basic functionality
                info["functional"] = True
                # Try to get safe imports, but handle if not available
                try:
                    info["safe_imports"] = list(fickling.hook.SAFE_ML_IMPORTS)
                except AttributeError:
                    info["safe_imports"] = []
            except Exception as e:
                info["functional"] = False
                info["error"] = str(e)
        
        return info
    
    def cleanup(self) -> None:
        """Cleanup security guard resources."""
        self._deactivate_fickling_hooks()


# Global security guard instance
security_guard = SecurityGuard() 