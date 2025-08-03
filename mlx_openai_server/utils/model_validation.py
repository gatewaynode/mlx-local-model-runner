"""
Model validation utilities for the MLX OpenAI API Server.

This module provides comprehensive model validation and integrity checking.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from ..models.internal_models import ModelMetadata, ModelValidationResult

logger = logging.getLogger(__name__)


@dataclass
class ValidationRule:
    """A validation rule for model files."""
    name: str
    description: str
    severity: str  # "error", "warning", "info"
    check_function: callable


class ModelValidator:
    """
    Comprehensive model validation with configurable rules.
    
    This class provides extensive validation for model files,
    configurations, and metadata to ensure model integrity.
    """
    
    def __init__(self):
        """Initialize the model validator with default rules."""
        self.rules = self._create_default_rules()
    
    def _create_default_rules(self) -> List[ValidationRule]:
        """Create default validation rules."""
        return [
            ValidationRule(
                name="required_files",
                description="Check for required model files",
                severity="error",
                check_function=self._check_required_files
            ),
            ValidationRule(
                name="tokenizer_files",
                description="Check for tokenizer files",
                severity="error",
                check_function=self._check_tokenizer_files
            ),
            ValidationRule(
                name="config_file",
                description="Check for configuration file",
                severity="warning",
                check_function=self._check_config_file
            ),
            ValidationRule(
                name="model_files",
                description="Check for model weight files",
                severity="error",
                check_function=self._check_model_files
            ),
            ValidationRule(
                name="file_permissions",
                description="Check file permissions",
                severity="warning",
                check_function=self._check_file_permissions
            ),
            ValidationRule(
                name="config_validity",
                description="Validate configuration file format",
                severity="error",
                check_function=self._check_config_validity
            ),
            ValidationRule(
                name="model_size",
                description="Check model file sizes",
                severity="info",
                check_function=self._check_model_size
            ),
            ValidationRule(
                name="directory_structure",
                description="Check directory structure",
                severity="info",
                check_function=self._check_directory_structure
            )
        ]
    
    def validate_model(self, model_path: str, model_name: str) -> ModelValidationResult:
        """
        Validate a model directory.
        
        Args:
            model_path: Path to the model directory
            model_name: Name of the model
            
        Returns:
            ModelValidationResult with validation status
        """
        errors = []
        warnings = []
        info = []
        
        if not os.path.exists(model_path):
            errors.append(f"Model directory does not exist: {model_path}")
            return ModelValidationResult(
                is_valid=False,
                model_name=model_name,
                validation_errors=errors
            )
        
        if not os.path.isdir(model_path):
            errors.append(f"Model path is not a directory: {model_path}")
            return ModelValidationResult(
                is_valid=False,
                model_name=model_name,
                validation_errors=errors
            )
        
        # Run all validation rules
        for rule in self.rules:
            try:
                rule_result = rule.check_function(model_path, model_name)
                if rule_result:
                    if rule.severity == "error":
                        errors.extend(rule_result)
                    elif rule.severity == "warning":
                        warnings.extend(rule_result)
                    elif rule.severity == "info":
                        info.extend(rule_result)
            except Exception as e:
                logger.error(f"Error running validation rule {rule.name}: {e}")
                errors.append(f"Validation rule {rule.name} failed: {str(e)}")
        
        # Extract metadata if possible
        metadata = self._extract_metadata(model_path, model_name)
        
        return ModelValidationResult(
            is_valid=len(errors) == 0,
            model_name=model_name,
            validation_errors=errors,
            warnings=warnings,
            metadata=metadata
        )
    
    def _check_required_files(self, model_path: str, model_name: str) -> List[str]:
        """Check for required model files."""
        errors = []
        
        # Check for at least one model file
        model_files = ["model.safetensors", "pytorch_model.bin", "model.pt"]
        has_model_file = any(os.path.exists(os.path.join(model_path, f)) for f in model_files)
        
        if not has_model_file:
            # Check for sharded model files
            sharded_files = [f for f in os.listdir(model_path) if f.startswith("model-") and f.endswith(".safetensors")]
            index_file = os.path.join(model_path, "model.safetensors.index.json")
            
            if not (len(sharded_files) > 0 and os.path.exists(index_file)):
                errors.append("No model weight files found")
        
        return errors
    
    def _check_tokenizer_files(self, model_path: str, model_name: str) -> List[str]:
        """Check for tokenizer files."""
        errors = []
        
        required_tokenizer_files = ["tokenizer.json", "tokenizer_config.json"]
        for file in required_tokenizer_files:
            if not os.path.exists(os.path.join(model_path, file)):
                errors.append(f"Missing required tokenizer file: {file}")
        
        return errors
    
    def _check_config_file(self, model_path: str, model_name: str) -> List[str]:
        """Check for configuration file."""
        warnings = []
        
        config_files = ["config.json", "config.yaml", "config.yml"]
        has_config = any(os.path.exists(os.path.join(model_path, f)) for f in config_files)
        
        if not has_config:
            warnings.append("No configuration file found")
        
        return warnings
    
    def _check_model_files(self, model_path: str, model_name: str) -> List[str]:
        """Check for model weight files."""
        errors = []
        
        # Check for single model file
        model_files = ["model.safetensors", "pytorch_model.bin", "model.pt"]
        has_single_file = any(os.path.exists(os.path.join(model_path, f)) for f in model_files)
        
        if has_single_file:
            return errors
        
        # Check for sharded model files
        sharded_files = [f for f in os.listdir(model_path) if f.startswith("model-") and f.endswith(".safetensors")]
        index_file = os.path.join(model_path, "model.safetensors.index.json")
        
        if len(sharded_files) == 0:
            errors.append("No model weight files found")
        elif not os.path.exists(index_file):
            errors.append("Sharded model files found but missing index file")
        
        return errors
    
    def _check_file_permissions(self, model_path: str, model_name: str) -> List[str]:
        """Check file permissions."""
        warnings = []
        
        if not os.access(model_path, os.R_OK):
            warnings.append("No read permission for model directory")
        
        # Check permissions for key files
        key_files = ["tokenizer.json", "config.json"]
        for file in key_files:
            file_path = os.path.join(model_path, file)
            if os.path.exists(file_path) and not os.access(file_path, os.R_OK):
                warnings.append(f"No read permission for {file}")
        
        return warnings
    
    def _check_config_validity(self, model_path: str, model_name: str) -> List[str]:
        """Validate configuration file format."""
        errors = []
        
        config_file = os.path.join(model_path, "config.json")
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    config = json.load(f)
                
                # Basic config validation
                if not isinstance(config, dict):
                    errors.append("Configuration file is not a valid JSON object")
                
            except json.JSONDecodeError as e:
                errors.append(f"Invalid JSON in configuration file: {e}")
            except Exception as e:
                errors.append(f"Error reading configuration file: {e}")
        
        return errors
    
    def _check_model_size(self, model_path: str, model_name: str) -> List[str]:
        """Check model file sizes."""
        info = []
        
        total_size = 0
        file_count = 0
        
        for root, dirs, files in os.walk(model_path):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    file_size = os.path.getsize(file_path)
                    total_size += file_size
                    file_count += 1
                except OSError:
                    pass
        
        if total_size > 0:
            size_mb = total_size / (1024 * 1024)
            info.append(f"Model size: {size_mb:.2f} MB ({file_count} files)")
        
        return info
    
    def _check_directory_structure(self, model_path: str, model_name: str) -> List[str]:
        """Check directory structure."""
        info = []
        
        files = os.listdir(model_path)
        info.append(f"Directory contains {len(files)} files/directories")
        
        # List key files
        key_files = [f for f in files if f in ["tokenizer.json", "config.json", "model.safetensors"]]
        if key_files:
            info.append(f"Key files found: {', '.join(key_files)}")
        
        return info
    
    def _extract_metadata(self, model_path: str, model_name: str) -> Optional[ModelMetadata]:
        """Extract metadata from model files."""
        try:
            config_file = os.path.join(model_path, "config.json")
            if not os.path.exists(config_file):
                return None
            
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            # Extract common metadata fields
            model_type = config.get("model_type", "unknown")
            
            # Try different parameter field names
            parameters = 0
            param_fields = ["num_parameters", "n_parameters", "parameters", "model_size"]
            for field in param_fields:
                if field in config:
                    parameters = config[field]
                    break
            
            # Try different context length field names
            context_length = 0
            context_fields = ["max_position_embeddings", "n_positions", "context_length", "max_sequence_length"]
            for field in context_fields:
                if field in config:
                    context_length = config[field]
                    break
            
            return ModelMetadata(
                name=model_name,
                path=model_path,
                model_type=model_type,
                parameters=parameters,
                context_length=context_length
            )
            
        except Exception as e:
            logger.warning(f"Failed to extract metadata for {model_name}: {e}")
            return None
    
    def add_validation_rule(self, rule: ValidationRule) -> None:
        """Add a custom validation rule."""
        self.rules.append(rule)
    
    def remove_validation_rule(self, rule_name: str) -> None:
        """Remove a validation rule by name."""
        self.rules = [rule for rule in self.rules if rule.name != rule_name]
    
    def get_validation_rules(self) -> List[Dict[str, Any]]:
        """Get list of validation rules."""
        return [
            {
                "name": rule.name,
                "description": rule.description,
                "severity": rule.severity
            }
            for rule in self.rules
        ]
    
    def validate_model_quick(self, model_path: str, model_name: str) -> bool:
        """
        Quick validation check.
        
        Args:
            model_path: Path to the model directory
            model_name: Name of the model
            
        Returns:
            True if model is valid, False otherwise
        """
        if not os.path.exists(model_path) or not os.path.isdir(model_path):
            return False
        
        # Check for essential files
        has_tokenizer = os.path.exists(os.path.join(model_path, "tokenizer.json"))
        has_model = (
            os.path.exists(os.path.join(model_path, "model.safetensors")) or
            os.path.exists(os.path.join(model_path, "pytorch_model.bin")) or
            os.path.exists(os.path.join(model_path, "model.pt")) or
            any(f.startswith("model-") and f.endswith(".safetensors") for f in os.listdir(model_path))
        )
        
        return has_tokenizer and has_model


# Global model validator instance
model_validator = ModelValidator() 