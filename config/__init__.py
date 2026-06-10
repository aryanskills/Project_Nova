"""
Project Nova Configuration Package
==================================

This package contains all configuration files and settings for the Project Nova
Equitable Credit Scoring Engine for GrabHack 2025.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

from .model_config import ModelConfig
from .config import load_config, get_config

__version__ = "1.0.0"
__all__ = ["ModelConfig", "load_config", "get_config"]
