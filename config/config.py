"""
Project Nova Configuration Helper
===============================

Simple helper module for easy configuration access across the project.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from .model_config import (
    ConfigManager,
    load_config, 
    get_config,
    get_model_hyperparameters,
    get_fairness_thresholds,
    get_protected_attributes,
    is_model_enabled
)

# Initialize global configuration
config = load_config()

# Export commonly used configuration objects
project_config = config.get_project_config()
data_config = config.get_data_config()
model_config = config.get_model_config()
fairness_config = config.get_fairness_config()
evaluation_config = config.get_evaluation_config()
api_config = config.get_api_config()
explainability_config = config.get_explainability_config()
monitoring_config = config.get_monitoring_config()

__all__ = [
    'config',
    'project_config',
    'data_config', 
    'model_config',
    'fairness_config',
    'evaluation_config',
    'api_config',
    'explainability_config',
    'monitoring_config',
    'get_model_hyperparameters',
    'get_fairness_thresholds',
    'get_protected_attributes',
    'is_model_enabled'
]
