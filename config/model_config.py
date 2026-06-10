"""
Project Nova Model Configuration Module
======================================

This module provides configuration management for Project Nova's machine learning
models, fairness constraints, and system settings.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ProjectConfig:
    """Project metadata configuration"""
    name: str = "Project Nova"
    version: str = "1.0.0"
    description: str = "Equitable Credit Scoring Engine for Grab's Gig Workers"
    team: str = "Professional Winners"
    members: List[str] = field(default_factory=lambda: ["Aryan Singh", "Arnavv Agnihotri"])
    college: str = "Birla Institute of Technology, Mesra"


@dataclass
class DataConfig:
    """Data configuration settings"""
    raw_data_path: str = "data/raw/"
    processed_data_path: str = "data/processed/"
    external_data_path: str = "data/external/"
    num_samples: int = 50000
    train_split: float = 0.7
    validation_split: float = 0.15
    test_split: float = 0.15
    random_state: int = 42
    numerical_features: List[str] = field(default_factory=list)
    categorical_features: List[str] = field(default_factory=list)
    derived_features: List[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    """Machine Learning model configuration"""
    
    # Logistic Regression
    logistic_regression: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'hyperparameters': {
            'C': [0.1, 1.0, 10.0],
            'penalty': ['l1', 'l2', 'elasticnet'],
            'solver': ['liblinear', 'saga'],
            'max_iter': 1000
        }
    })
    
    # Random Forest
    random_forest: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'hyperparameters': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'bootstrap': [True, False]
        }
    })
    
    # XGBoost
    xgboost: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'hyperparameters': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
    })
    
    # Neural Network
    neural_network: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'architecture': {
            'hidden_layers': [128, 64, 32],
            'dropout_rate': 0.3,
            'activation': 'relu',
            'output_activation': 'sigmoid'
        },
        'training': {
            'epochs': 100,
            'batch_size': 32,
            'learning_rate': 0.001,
            'optimizer': 'adam',
            'early_stopping_patience': 10
        }
    })
    
    # Graph Neural Network
    graph_neural_network: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'architecture': {
            'hidden_dim': 64,
            'num_layers': 3,
            'dropout': 0.2,
            'aggregation': 'mean'
        },
        'training': {
            'epochs': 200,
            'batch_size': 64,
            'learning_rate': 0.001
        }
    })
    
    # Ensemble Configuration
    ensemble: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'method': 'voting',  # voting, stacking, blending
        'weights': 'uniform'  # uniform, performance_based
    })


@dataclass
class FairnessConfig:
    """Fairness and bias mitigation configuration"""
    protected_attributes: List[str] = field(default_factory=lambda: [
        "gender", "age_group", "city", "education_level"
    ])
    
    metrics: List[str] = field(default_factory=lambda: [
        "demographic_parity", "equalized_odds", "equalized_opportunity", 
        "calibration", "individual_fairness"
    ])
    
    thresholds: Dict[str, float] = field(default_factory=lambda: {
        'demographic_parity': 0.1,
        'equalized_odds': 0.1,
        'equalized_opportunity': 0.1,
        'calibration': 0.05
    })
    
    bias_mitigation: Dict[str, List[str]] = field(default_factory=lambda: {
        'preprocessing': ['reweighting', 'disparate_impact_remover'],
        'inprocessing': ['adversarial_debiasing', 'fairness_constraints'],
        'postprocessing': ['calibrated_equalized_odds', 'reject_option_classification']
    })


@dataclass
class EvaluationConfig:
    """Model evaluation configuration"""
    primary_metrics: List[str] = field(default_factory=lambda: [
        "auc_roc", "auc_pr", "accuracy", "precision", "recall", "f1_score"
    ])
    
    fairness_metrics: List[str] = field(default_factory=lambda: [
        "demographic_parity_difference", "equalized_odds_difference",
        "average_odds_difference", "calibration_difference"
    ])
    
    cross_validation: Dict[str, Any] = field(default_factory=lambda: {
        'folds': 5,
        'stratified': True,
        'random_state': 42
    })


@dataclass
class APIConfig:
    """API configuration settings"""
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = True
    reload: bool = True
    
    endpoints: Dict[str, str] = field(default_factory=lambda: {
        'predict': '/predict',
        'explain': '/explain',
        'fairness': '/fairness',
        'health': '/health'
    })
    
    rate_limiting: Dict[str, int] = field(default_factory=lambda: {
        'requests_per_minute': 100
    })
    
    cors: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'origins': ["*"]
    })


@dataclass
class ExplainabilityConfig:
    """Model explainability configuration"""
    shap: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'explainer_type': 'tree',
        'num_background_samples': 100
    })
    
    lime: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'num_features': 10,
        'num_samples': 5000
    })
    
    feature_importance: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'methods': ['permutation', 'built_in', 'drop_column']
    })


@dataclass
class MonitoringConfig:
    """Model and system monitoring configuration"""
    model_drift: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'threshold': 0.1,
        'check_frequency': 'daily'
    })
    
    bias_monitoring: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'frequency': 'real_time',
        'alert_threshold': 0.05
    })
    
    performance_monitoring: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'metrics_to_track': ['accuracy', 'auc_roc', 'precision', 'recall'],
        'alert_threshold': 0.05
    })


class ConfigManager:
    """
    Central configuration manager for Project Nova

    This class loads and manages all configuration settings from YAML files
    and provides easy access to different configuration sections.
    """

    def __init__(self, config_path: str = None):
        """
        Initialize configuration manager

        Args:
            config_path: Path to configuration YAML file
        """
        if config_path is None:
            # Default to config.yaml in the same directory
            config_path = Path(__file__).parent / "config.yaml"
        
        self.config_path = Path(config_path)
        self._config_data = {}
        self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    self._config_data = yaml.safe_load(f)
                logger.info(f"Configuration loaded from {self.config_path}")
            else:
                logger.warning(f"Config file not found at {self.config_path}, using defaults")
                self._config_data = {}
                
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            self._config_data = {}
        
        return self._config_data
    
    def get_project_config(self) -> ProjectConfig:
        """Get project configuration"""
        project_data = self._config_data.get('project', {})
        return ProjectConfig(**project_data)
    
    def get_data_config(self) -> DataConfig:
        """Get data configuration"""
        data_section = self._config_data.get('data', {})
        features = data_section.get('features', {})
        
        return DataConfig(
            raw_data_path=data_section.get('raw_data_path', 'data/raw/'),
            processed_data_path=data_section.get('processed_data_path', 'data/processed/'),
            external_data_path=data_section.get('external_data_path', 'data/external/'),
            num_samples=data_section.get('num_samples', 50000),
            train_split=data_section.get('train_split', 0.7),
            validation_split=data_section.get('validation_split', 0.15),
            test_split=data_section.get('test_split', 0.15),
            random_state=data_section.get('random_state', 42),
            numerical_features=features.get('numerical', []),
            categorical_features=features.get('categorical', []),
            derived_features=features.get('derived', [])
        )
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration"""
        models_section = self._config_data.get('models', {})
        algorithms = models_section.get('algorithms', {})
        ensemble = models_section.get('ensemble', {})
        
        return ModelConfig(
            logistic_regression=algorithms.get('logistic_regression', {}),
            random_forest=algorithms.get('random_forest', {}),
            xgboost=algorithms.get('xgboost', {}),
            neural_network=algorithms.get('neural_network', {}),
            graph_neural_network=algorithms.get('graph_neural_network', {}),
            ensemble=ensemble
        )
    
    def get_fairness_config(self) -> FairnessConfig:
        """Get fairness configuration"""
        fairness_data = self._config_data.get('fairness', {})
        return FairnessConfig(
            protected_attributes=fairness_data.get('protected_attributes', []),
            metrics=fairness_data.get('metrics', []),
            thresholds=fairness_data.get('thresholds', {}),
            bias_mitigation=fairness_data.get('bias_mitigation', {})
        )
    
    def get_evaluation_config(self) -> EvaluationConfig:
        """Get evaluation configuration"""
        eval_data = self._config_data.get('evaluation', {})
        metrics_section = eval_data.get('metrics', {})
        
        return EvaluationConfig(
            primary_metrics=metrics_section.get('primary', []),
            fairness_metrics=metrics_section.get('fairness', []),
            cross_validation=eval_data.get('cross_validation', {})
        )
    
    def get_api_config(self) -> APIConfig:
        """Get API configuration"""
        api_data = self._config_data.get('api', {})
        return APIConfig(
            host=api_data.get('host', '0.0.0.0'),
            port=api_data.get('port', 8000),
            debug=api_data.get('debug', True),
            reload=api_data.get('reload', True),
            endpoints=api_data.get('endpoints', {}),
            rate_limiting=api_data.get('rate_limiting', {}),
            cors=api_data.get('cors', {})
        )
    
    def get_explainability_config(self) -> ExplainabilityConfig:
        """Get explainability configuration"""
        explain_data = self._config_data.get('explainability', {})
        return ExplainabilityConfig(
            shap=explain_data.get('shap', {}),
            lime=explain_data.get('lime', {}),
            feature_importance=explain_data.get('feature_importance', {})
        )
    
    def get_monitoring_config(self) -> MonitoringConfig:
        """Get monitoring configuration"""
        monitor_data = self._config_data.get('monitoring', {})
        return MonitoringConfig(
            model_drift=monitor_data.get('model_drift', {}),
            bias_monitoring=monitor_data.get('bias_monitoring', {}),
            performance_monitoring=monitor_data.get('performance_monitoring', {})
        )
    
    def get_config_value(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key_path: Dot-separated path to configuration value (e.g., 'models.xgboost.enabled')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self._config_data
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def update_config_value(self, key_path: str, new_value: Any) -> None:
        """
        Update configuration value using dot notation
        
        Args:
            key_path: Dot-separated path to configuration value
            new_value: New value to set
        """
        keys = key_path.split('.')
        config = self._config_data
        
        # Navigate to the parent of the target key
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        # Set the final value
        config[keys[-1]] = new_value
        logger.info(f"Updated config: {key_path} = {new_value}")
    
    def save_config(self, output_path: str = None) -> None:
        """
        Save current configuration to YAML file
        
        Args:
            output_path: Path to save configuration (defaults to current config path)
        """
        if output_path is None:
            output_path = self.config_path
        
        try:
            with open(output_path, 'w') as f:
                yaml.dump(self._config_data, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")


# Global configuration manager instance
_config_manager = None

def load_config(config_path: str = None) -> ConfigManager:
    """
    Load configuration and return ConfigManager instance
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        ConfigManager instance
    """
    global _config_manager
    _config_manager = ConfigManager(config_path)
    return _config_manager


def get_config() -> ConfigManager:
    """
    Get global ConfigManager instance
    
    Returns:
        ConfigManager instance
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


# Convenience functions for quick access to common configurations
def get_model_hyperparameters(model_name: str) -> Dict[str, Any]:
    """Get hyperparameters for a specific model"""
    config = get_config()
    model_config = config.get_model_config()
    return getattr(model_config, model_name, {}).get('hyperparameters', {})


def get_fairness_thresholds() -> Dict[str, float]:
    """Get fairness metric thresholds"""
    config = get_config()
    fairness_config = config.get_fairness_config()
    return fairness_config.thresholds


def get_protected_attributes() -> List[str]:
    """Get list of protected attributes for fairness analysis"""
    config = get_config()
    fairness_config = config.get_fairness_config()
    return fairness_config.protected_attributes


def is_model_enabled(model_name: str) -> bool:
    """Check if a specific model is enabled"""
    config = get_config()
    return config.get_config_value(f'models.algorithms.{model_name}.enabled', False)


if __name__ == "__main__":
    # Example usage and testing
    print("Project Nova Configuration Module")
    print("=" * 50)
    
    # Load configuration
    config_manager = load_config()
    
    # Test different configuration sections
    project_config = config_manager.get_project_config()
    print(f"Project: {project_config.name}")
    print(f"Team: {project_config.team}")
    print(f"Members: {', '.join(project_config.members)}")
    
    data_config = config_manager.get_data_config()
    print(f"\nDataset size: {data_config.num_samples}")
    print(f"Train/Val/Test split: {data_config.train_split}/{data_config.validation_split}/{data_config.test_split}")
    
    # Test model configuration
    model_config = config_manager.get_model_config()
    print(f"\nXGBoost enabled: {model_config.xgboost.get('enabled', False)}")
    print(f"Neural Network hidden layers: {model_config.neural_network.get('architecture', {}).get('hidden_layers', [])}")
    
    # Test fairness configuration
    fairness_config = config_manager.get_fairness_config()
    print(f"\nProtected attributes: {fairness_config.protected_attributes}")
    print(f"Fairness metrics: {fairness_config.metrics}")
    
    print("\nConfiguration loaded successfully!")
