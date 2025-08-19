#!/usr/bin/env python3
"""
YAML Schema Validation for Model Configuration

This module provides JSON Schema validation for YAML configuration files
to ensure they conform to the expected structure and contain valid values.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    import jsonschema
    from jsonschema import validate, ValidationError, Draft7Validator
    JSONSCHEMA_AVAILABLE = True
except ImportError:
    JSONSCHEMA_AVAILABLE = False


class YAMLSchemaValidator:
    """
    YAML configuration schema validator using JSON Schema.
    
    This class provides comprehensive validation of YAML configuration files
    against a predefined JSON schema, ensuring configuration correctness and
    providing helpful error messages for invalid configurations.
    """
    
    def __init__(self, schema_path: str = "config_schema.json", logger: Optional[logging.Logger] = None):
        """
        Initialize the schema validator.
        
        Args:
            schema_path: Path to the JSON schema file
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.schema_path = Path(schema_path)
        self.schema = None
        self.validator = None
        
        if not JSONSCHEMA_AVAILABLE:
            self.logger.warning("⚠️ jsonschema package not available, schema validation disabled")
            return
        
        self._load_schema()
    
    def _load_schema(self) -> None:
        """Load the JSON schema from file."""
        if not self.schema_path.exists():
            self.logger.warning(f"⚠️ Schema file not found: {self.schema_path}")
            return
        
        try:
            with open(self.schema_path, 'r', encoding='utf-8') as f:
                self.schema = json.load(f)
            
            # Create validator instance
            self.validator = Draft7Validator(self.schema)
            
            self.logger.debug(f"✅ Schema loaded from: {self.schema_path}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to load schema from {self.schema_path}: {e}")
            self.schema = None
            self.validator = None
    
    def validate_config(self, config_data: Dict[str, Any]) -> tuple[bool, List[str]]:
        """
        Validate configuration data against the schema.
        
        Args:
            config_data: Configuration dictionary to validate
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        if not JSONSCHEMA_AVAILABLE or not self.validator:
            self.logger.debug("Schema validation skipped (not available)")
            return True, []
        
        try:
            # Validate against schema
            self.validator.validate(config_data)
            self.logger.debug("✅ Configuration passed schema validation")
            return True, []
            
        except ValidationError as e:
            error_messages = self._format_validation_errors([e])
            self.logger.warning(f"⚠️ Configuration schema validation failed: {len(error_messages)} error(s)")
            return False, error_messages
        
        except Exception as e:
            error_msg = f"Schema validation error: {e}"
            self.logger.error(f"❌ {error_msg}")
            return False, [error_msg]
    
    def validate_config_comprehensive(self, config_data: Dict[str, Any]) -> tuple[bool, List[str], List[str]]:
        """
        Comprehensive validation that collects all errors, not just the first one.
        
        Args:
            config_data: Configuration dictionary to validate
            
        Returns:
            Tuple of (is_valid, error_messages, warning_messages)
        """
        if not JSONSCHEMA_AVAILABLE or not self.validator:
            return True, [], ["Schema validation not available"]
        
        try:
            # Collect all validation errors
            errors = list(self.validator.iter_errors(config_data))
            
            if not errors:
                self.logger.debug("✅ Configuration passed comprehensive schema validation")
                return True, [], []
            
            error_messages = self._format_validation_errors(errors)
            warning_messages = self._generate_warnings(config_data)
            
            self.logger.warning(f"⚠️ Configuration validation found {len(error_messages)} error(s)")
            return False, error_messages, warning_messages
            
        except Exception as e:
            error_msg = f"Comprehensive validation error: {e}"
            self.logger.error(f"❌ {error_msg}")
            return False, [error_msg], []
    
    def _format_validation_errors(self, errors: List[ValidationError]) -> List[str]:
        """
        Format validation errors into human-readable messages.
        
        Args:
            errors: List of ValidationError objects
            
        Returns:
            List of formatted error messages
        """
        formatted_errors = []
        
        for error in errors:
            # Build path to the problematic field
            field_path = ".".join(str(p) for p in error.absolute_path) if error.absolute_path else "root"
            
            # Format the error message
            if error.validator == "enum":
                valid_values = ", ".join(f"'{v}'" for v in error.validator_value)
                message = f"Field '{field_path}': Invalid value '{error.instance}'. Valid options: {valid_values}"
            
            elif error.validator == "type":
                expected_type = error.validator_value
                actual_type = type(error.instance).__name__
                message = f"Field '{field_path}': Expected {expected_type}, got {actual_type}"
            
            elif error.validator == "minimum":
                minimum = error.validator_value
                message = f"Field '{field_path}': Value {error.instance} is below minimum {minimum}"
            
            elif error.validator == "maximum":
                maximum = error.validator_value
                message = f"Field '{field_path}': Value {error.instance} is above maximum {maximum}"
            
            elif error.validator == "minLength":
                min_length = error.validator_value
                message = f"Field '{field_path}': String too short (minimum length: {min_length})"
            
            elif error.validator == "pattern":
                pattern = error.validator_value
                message = f"Field '{field_path}': Value '{error.instance}' doesn't match pattern '{pattern}'"
            
            elif error.validator == "required":
                missing_fields = ", ".join(f"'{f}'" for f in error.validator_value)
                message = f"Missing required field(s): {missing_fields}"
            
            elif error.validator == "additionalProperties":
                extra_prop = list(error.validator_value)[0] if error.validator_value else "unknown"
                message = f"Field '{field_path}': Unexpected property '{extra_prop}'"
            
            else:
                # Generic error message
                message = f"Field '{field_path}': {error.message}"
            
            formatted_errors.append(message)
        
        return formatted_errors
    
    def _generate_warnings(self, config_data: Dict[str, Any]) -> List[str]:
        """
        Generate warnings for potentially problematic configurations.
        
        Args:
            config_data: Configuration dictionary
            
        Returns:
            List of warning messages
        """
        warnings = []
        
        # Check for mixed nested/flat structure
        has_nested = "models" in config_data
        has_flat = any(key.startswith(("embedding_", "reranker_", "lm_studio_")) for key in config_data)
        
        if has_nested and has_flat:
            warnings.append("Configuration mixes nested and flat structures. Nested structure takes precedence.")
        
        # Check for performance implications
        if config_data.get("performance", {}).get("target_latency_ms", 100) < 50:
            warnings.append("Very aggressive latency target (<50ms) may be difficult to achieve with quality models.")
        
        # Check for memory limits
        memory_limit = config_data.get("performance", {}).get("memory_limit_mb", 4096)
        if memory_limit < 1024:
            warnings.append("Low memory limit (<1GB) may cause model loading failures.")
        
        # Check for device/backend combinations
        models_section = config_data.get("models", {})
        for model_type in ["embedding", "reranker"]:
            model_config = models_section.get(model_type, {})
            device = model_config.get("device", "auto")
            backend = model_config.get("backend", "pytorch")
            
            if device == "cpu" and backend == "onnx":
                warnings.append(f"{model_type} model: ONNX backend with CPU may have limited performance benefits.")
        
        return warnings
    
    def get_schema_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded schema.
        
        Returns:
            Dictionary with schema information
        """
        if not self.schema:
            return {"available": False, "reason": "Schema not loaded"}
        
        return {
            "available": True,
            "title": self.schema.get("title", "Unknown"),
            "description": self.schema.get("description", "No description"),
            "schema_version": self.schema.get("$schema", "Unknown"),
            "properties_count": len(self.schema.get("properties", {})),
            "supports_nested": "models" in self.schema.get("properties", {}),
            "supports_flat": any(key.startswith(("embedding_", "reranker_")) 
                               for key in self.schema.get("properties", {}))
        }
    
    def validate_file(self, file_path: str) -> tuple[bool, List[str], List[str]]:
        """
        Validate a YAML configuration file.
        
        Args:
            file_path: Path to YAML file to validate
            
        Returns:
            Tuple of (is_valid, error_messages, warning_messages)
        """
        try:
            import yaml
            
            with open(file_path, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            if not config_data:
                return False, ["Configuration file is empty"], []
            
            return self.validate_config_comprehensive(config_data)
            
        except FileNotFoundError:
            return False, [f"Configuration file not found: {file_path}"], []
        
        except yaml.YAMLError as e:
            return False, [f"Invalid YAML syntax: {e}"], []
        
        except Exception as e:
            return False, [f"Error validating file: {e}"], []


def validate_yaml_config(config_data: Dict[str, Any], 
                        schema_path: str = "config_schema.json") -> tuple[bool, List[str]]:
    """
    Convenience function to validate configuration data.
    
    Args:
        config_data: Configuration dictionary to validate
        schema_path: Path to JSON schema file
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    validator = YAMLSchemaValidator(schema_path)
    is_valid, errors = validator.validate_config(config_data)
    return is_valid, errors


def validate_yaml_file(file_path: str, 
                      schema_path: str = "config_schema.json") -> tuple[bool, List[str], List[str]]:
    """
    Convenience function to validate a YAML configuration file.
    
    Args:
        file_path: Path to YAML file to validate
        schema_path: Path to JSON schema file
        
    Returns:
        Tuple of (is_valid, error_messages, warning_messages)
    """
    validator = YAMLSchemaValidator(schema_path)
    return validator.validate_file(file_path)


if __name__ == "__main__":
    # Demo usage
    print("🔍 YAML Schema Validator Demo")
    print("=" * 40)
    
    validator = YAMLSchemaValidator()
    schema_info = validator.get_schema_info()
    
    print(f"Schema available: {schema_info['available']}")
    if schema_info['available']:
        print(f"Schema title: {schema_info['title']}")
        print(f"Properties count: {schema_info['properties_count']}")
        print(f"Supports nested structure: {schema_info['supports_nested']}")
        print(f"Supports flat structure: {schema_info['supports_flat']}")
    
    # Test with sample configuration
    if Path("model_config_sample.yaml").exists():
        print(f"\n🧪 Validating sample configuration...")
        is_valid, errors, warnings = validator.validate_file("model_config_sample.yaml")
        
        if is_valid:
            print("✅ Sample configuration is valid")
        else:
            print(f"❌ Sample configuration has {len(errors)} error(s):")
            for error in errors:
                print(f"  - {error}")
        
        if warnings:
            print(f"⚠️ {len(warnings)} warning(s):")
            for warning in warnings:
                print(f"  - {warning}")