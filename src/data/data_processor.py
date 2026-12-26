"""
Data Processor for Project Nova
==============================

This module handles data loading, cleaning, validation, and preprocessing
for the Grab partner credit scoring dataset with focus on fairness and data quality.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Comprehensive data processing class for Project Nova
    
    Handles loading, cleaning, validation, and preprocessing of Grab partner data
    for credit scoring models with focus on fairness and data quality.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize DataProcessor with configuration
        
        Args:
            config_path: Path to configuration file (optional)
        """
        self.config_path = config_path
        self.feature_mappings = {}
        self.numerical_features = []
        self.categorical_features = []
        self.derived_features = []
        self.protected_attributes = []
        self.target_column = 'credit_default'
        self.partner_id_column = 'partner_id'
        
        # Preprocessing objects
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        
        # Data quality tracking
        self.data_quality_report = {}
        
        self._load_feature_mappings()
    
    def _load_feature_mappings(self):
        """Load feature mappings from external configuration"""
        try:
            mappings_path = Path("data/external/feature_mappings.json")
            if mappings_path.exists():
                with open(mappings_path, 'r') as f:
                    self.feature_mappings = json.load(f)
                
                # Extract feature lists
                self.numerical_features = list(self.feature_mappings.get('numerical_features', {}).keys())
                self.categorical_features = list(self.feature_mappings.get('categorical_features', {}).keys())
                self.derived_features = list(self.feature_mappings.get('derived_features', {}).keys())
                self.protected_attributes = self.feature_mappings.get('protected_attributes', {}).get('attributes', [])
                
                logger.info(f"Loaded feature mappings: {len(self.numerical_features)} numerical, "
                          f"{len(self.categorical_features)} categorical, {len(self.derived_features)} derived")
            else:
                logger.warning("Feature mappings file not found, using defaults")
                self._set_default_features()
                
        except Exception as e:
            logger.error(f"Error loading feature mappings: {e}")
            self._set_default_features()
    
    def _set_default_features(self):
        """Set default feature lists if mappings file not found"""
        self.numerical_features = [
            "account_age_months",
            "monthly_earnings",
            "trip_frequency",
            "avg_rating",
            "completion_rate",
            "avg_trip_distance",
            "peak_hours_ratio",
            "weekly_active_days",
            "customer_complaints",
            "bonus_earnings_ratio",
        ]
        self.categorical_features = [
            "partner_type",
            "vehicle_type",
            "service_type",
        ]
        self.derived_features = [
            "earnings_stability_score",
            "customer_satisfaction_index",
            "platform_engagement_score",
            "risk_behavior_score",
        ]
        self.protected_attributes = ["gender", "age_group", "city", "education_level", "marital_status"]

    
    def load_data(self, file_path: str, data_type: str = "raw") -> pd.DataFrame:
        """
        Load data from CSV file with validation
        
        Args:
            file_path: Path to CSV file
            data_type: Type of data ('raw', 'train', 'validation', 'test')
            
        Returns:
            Loaded and validated DataFrame
        """
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded {data_type} data: {df.shape[0]} rows, {df.shape[1]} columns")
            
            # Basic validation
            self._validate_data(df, data_type)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {e}")
            raise
    
    def _validate_data(self, df: pd.DataFrame, data_type: str):
        """
        Validate loaded data for completeness and correctness
        
        Args:
            df: DataFrame to validate
            data_type: Type of data being validated
        """
        # Check required columns
        required_columns = (self.numerical_features + self.categorical_features + 
                          self.derived_features + [self.partner_id_column])
        
        if data_type != "prediction":  # Target not required for prediction data
            required_columns.append(self.target_column)
        
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            logger.warning(f"Missing columns in {data_type} data: {missing_columns}")
        
        # Check data types and ranges
        self._validate_numerical_ranges(df)
        self._validate_categorical_values(df)
        
        # Check for duplicates
        duplicates = df[self.partner_id_column].duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate partner IDs in {data_type} data")
        
        logger.info(f"Data validation completed for {data_type} data")
    
    def _validate_numerical_ranges(self, df: pd.DataFrame):
        """Validate numerical features are within expected ranges"""
        validation_rules = {
            'monthly_earnings': (500, 10000),  # SGD
            'avg_rating': (1.0, 5.0),
            'completion_rate': (0.0, 1.0),
            'account_age_months': (0, 100),
            'avg_trip_distance': (0, 100),
            'peak_hours_ratio': (0.0, 1.0),
            'weekly_active_days': (0, 7),
            'customer_complaints': (0, 50),
            'bonus_earnings_ratio': (0.0, 1.0)
        }
        
        for feature, (min_val, max_val) in validation_rules.items():
            if feature in df.columns:
                out_of_range = ((df[feature] < min_val) | (df[feature] > max_val)).sum()
                if out_of_range > 0:
                    logger.warning(f"{feature}: {out_of_range} values out of range [{min_val}, {max_val}]")
    
    def _validate_categorical_values(self, df: pd.DataFrame):
        """Validate categorical features have expected values"""
        expected_values = {
            'partner_type': ['driver', 'delivery', 'merchant'],
            'gender': ['male', 'female', 'other'],
            'city': ['Singapore', 'Jakarta', 'Manila', 'Bangkok', 'Kuala Lumpur', 'Ho Chi Minh City']
        }
        
        for feature, valid_values in expected_values.items():
            if feature in df.columns:
                invalid_values = set(df[feature].unique()) - set(valid_values)
                if invalid_values:
                    logger.warning(f"{feature}: unexpected values found: {invalid_values}")
    
    def generate_data_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive data quality report
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary containing data quality metrics
        """
        report = {
            'dataset_info': {
                'rows': len(df),
                'columns': len(df.columns),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
            },
            'missing_values': {},
            'duplicates': {
                'total_duplicates': df.duplicated().sum(),
                'partner_id_duplicates': df[self.partner_id_column].duplicated().sum() if self.partner_id_column in df.columns else 0
            },
            'data_types': df.dtypes.to_dict(),
            'numerical_stats': {},
            'categorical_stats': {},
            'target_distribution': {}
        }
        
        # Missing values analysis
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            report['missing_values'][col] = {
                'count': int(missing_count),
                'percentage': round(missing_pct, 2)
            }
        
        # Numerical features statistics
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if col != self.partner_id_column:
                stats = df[col].describe()
                report['numerical_stats'][col] = {
                    'mean': round(stats['mean'], 3),
                    'std': round(stats['std'], 3),
                    'min': round(stats['min'], 3),
                    'max': round(stats['max'], 3),
                    'outliers': self._count_outliers(df[col])
                }
        
        # Categorical features statistics
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != self.partner_id_column:
                value_counts = df[col].value_counts()
                report['categorical_stats'][col] = {
                    'unique_values': len(value_counts),
                    'most_common': value_counts.index[0] if len(value_counts) > 0 else None,
                    'distribution': value_counts.head(5).to_dict()
                }
        
        # Target distribution (if available)
        if self.target_column in df.columns:
            target_dist = df[self.target_column].value_counts(normalize=True)
            report['target_distribution'] = {
                'class_balance': target_dist.to_dict(),
                'default_rate': round(target_dist.get(1, 0), 3)
            }
        
        self.data_quality_report = report
        logger.info("Data quality report generated")
        
        return report
    
    def _count_outliers(self, series: pd.Series) -> int:
        """Count outliers using IQR method"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return ((series < lower_bound) | (series > upper_bound)).sum()
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = "auto") -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            df: DataFrame with potential missing values
            strategy: Strategy for handling missing values ('auto', 'drop', 'mean', 'median', 'mode', 'knn')
            
        Returns:
            DataFrame with missing values handled
        """
        df_processed = df.copy()
        
        if strategy == "auto":
            # Automatic strategy based on missing value percentage
            for col in df.columns:
                missing_pct = (df[col].isnull().sum() / len(df)) * 100
                
                if missing_pct == 0:
                    continue
                elif missing_pct > 50:
                    logger.warning(f"Dropping column {col} with {missing_pct:.1f}% missing values")
                    df_processed = df_processed.drop(columns=[col])
                elif col in self.numerical_features:
                    # Use median for numerical features
                    imputer = SimpleImputer(strategy='median')
                    df_processed[col] = imputer.fit_transform(df_processed[[col]]).ravel()
                    self.imputers[col] = imputer
                elif col in self.categorical_features:
                    # Use mode for categorical features  
                    imputer = SimpleImputer(strategy='most_frequent')
                    df_processed[col] = imputer.fit_transform(df_processed[[col]]).ravel()
                    self.imputers[col] = imputer
        
        elif strategy == "knn":
            # KNN imputation for numerical features
            numerical_cols = [col for col in self.numerical_features if col in df.columns]
            if numerical_cols:
                imputer = KNNImputer(n_neighbors=5)
                df_processed[numerical_cols] = imputer.fit_transform(df_processed[numerical_cols])
                self.imputers['knn_numerical'] = imputer
        
        logger.info(f"Missing values handled using {strategy} strategy")
        return df_processed
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features for machine learning
        
        Args:
            df: DataFrame with categorical features
            fit: Whether to fit encoders (True for training, False for inference)
            
        Returns:
            DataFrame with encoded categorical features
        """
        df_encoded = df.copy()
        
        for feature in self.categorical_features:
            if feature not in df.columns:
                continue
                
            if fit:
                # Fit and transform for training data
                encoder = LabelEncoder()
                df_encoded[feature] = encoder.fit_transform(df[feature].astype(str))
                self.encoders[feature] = encoder
                logger.debug(f"Fitted LabelEncoder for {feature}")
            else:
                # Transform for inference data
                if feature in self.encoders:
                    # Handle unseen categories
                    encoder = self.encoders[feature]
                    unique_values = set(df[feature].astype(str).unique())
                    known_values = set(encoder.classes_)
                    
                    if unique_values - known_values:
                        logger.warning(f"Unseen categories in {feature}: {unique_values - known_values}")
                        # Replace unseen categories with most frequent class
                        most_frequent = encoder.classes_[0]  # Assuming first class is most frequent
                        df_encoded[feature] = df[feature].astype(str).replace(
                            list(unique_values - known_values), most_frequent
                        )
                    
                    df_encoded[feature] = encoder.transform(df_encoded[feature].astype(str))
                else:
                    logger.warning(f"No encoder found for {feature}")
        
        return df_encoded
    
    def scale_numerical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler
        
        Args:
            df: DataFrame with numerical features
            fit: Whether to fit scalers (True for training, False for inference)
            
        Returns:
            DataFrame with scaled numerical features
        """
        df_scaled = df.copy()
        
        for feature in self.numerical_features:
            if feature not in df.columns:
                continue
                
            if fit:
                # Fit and transform for training data
                scaler = StandardScaler()
                df_scaled[feature] = scaler.fit_transform(df[[feature]]).ravel()
                self.scalers[feature] = scaler
                logger.debug(f"Fitted StandardScaler for {feature}")
            else:
                # Transform for inference data
                if feature in self.scalers:
                    scaler = self.scalers[feature]
                    df_scaled[feature] = scaler.transform(df[[feature]]).ravel()
                else:
                    logger.warning(f"No scaler found for {feature}")
        
        return df_scaled
    
    def prepare_features_and_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare features and target for machine learning
        
        Args:
            df: Processed DataFrame
            
        Returns:
            Tuple of (features_df, target_series, partner_ids)
        """
        # Select feature columns
        feature_columns = self.numerical_features + self.categorical_features + self.derived_features
        available_features = [col for col in feature_columns if col in df.columns]
        
        X = df[available_features].copy()
        
        # Get target if available (support legacy 'defaulted' column name as fallback)
        if self.target_column in df.columns:
            y = df[self.target_column]
        elif 'defaulted' in df.columns:
            y = df['defaulted']
        else:
            y = None
        
        # Get partner IDs
        partner_ids = df[self.partner_id_column] if self.partner_id_column in df.columns else None
        
        logger.info(f"Prepared features: {X.shape[1]} features, {X.shape[0]} samples")
        
        return X, y, partner_ids
    
    def process_data_pipeline(self, df: pd.DataFrame, fit: bool = True) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Complete data processing pipeline
        
        Args:
            df: Raw DataFrame
            fit: Whether to fit preprocessors (True for training, False for inference)
            
        Returns:
            Tuple of (processed_features, target, partner_ids)
        """
        logger.info("Starting data processing pipeline...")
        
        # 1. Handle missing values
        df_processed = self.handle_missing_values(df)
        
        # 2. Encode categorical features
        df_processed = self.encode_categorical_features(df_processed, fit=fit)
        
        # 3. Scale numerical features
        df_processed = self.scale_numerical_features(df_processed, fit=fit)
        
        # 4. Prepare final features and target
        X, y, partner_ids = self.prepare_features_and_target(df_processed)
        
        logger.info("Data processing pipeline completed successfully")
        
        return X, y, partner_ids
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names"""
        return self.numerical_features + self.categorical_features + self.derived_features
    
    def get_protected_attributes(self) -> List[str]:
        """Get list of protected attributes for fairness analysis"""
        return self.protected_attributes
    
    def save_preprocessors(self, output_dir: str):
        """Save fitted preprocessors for inference"""
        import pickle
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save scalers
        if self.scalers:
            with open(output_path / 'scalers.pkl', 'wb') as f:
                pickle.dump(self.scalers, f)
        
        # Save encoders
        if self.encoders:
            with open(output_path / 'encoders.pkl', 'wb') as f:
                pickle.dump(self.encoders, f)
        
        # Save imputers
        if self.imputers:
            with open(output_path / 'imputers.pkl', 'wb') as f:
                pickle.dump(self.imputers, f)
        
        logger.info(f"Preprocessors saved to {output_dir}")
    
    def load_preprocessors(self, input_dir: str):
        """Load fitted preprocessors for inference"""
        import pickle
        from pathlib import Path
        
        input_path = Path(input_dir)
        
        # Load scalers
        if (input_path / 'scalers.pkl').exists():
            with open(input_path / 'scalers.pkl', 'rb') as f:
                self.scalers = pickle.load(f)
        
        # Load encoders
        if (input_path / 'encoders.pkl').exists():
            with open(input_path / 'encoders.pkl', 'rb') as f:
                self.encoders = pickle.load(f)
        
        # Load imputers
        if (input_path / 'imputers.pkl').exists():
            with open(input_path / 'imputers.pkl', 'rb') as f:
                self.imputers = pickle.load(f)
        
        logger.info(f"Preprocessors loaded from {input_dir}")


if __name__ == "__main__":
    # Example usage and testing
    print("Project Nova Data Processor")
    print("=" * 50)
    
    # Initialize processor
    processor = DataProcessor()
    
    # Test loading data
    try:
        # Load training data
        train_df = processor.load_data("data/processed/train_data.csv", "train")
        
        # Generate data quality report
        quality_report = processor.generate_data_quality_report(train_df)
        print(f"\nDataset Info:")
        print(f"Rows: {quality_report['dataset_info']['rows']:,}")
        print(f"Columns: {quality_report['dataset_info']['columns']}")
        print(f"Memory Usage: {quality_report['dataset_info']['memory_usage_mb']:.1f} MB")
        
        # Process data
        X, y, partner_ids = processor.process_data_pipeline(train_df, fit=True)
        print(f"\nProcessed Features Shape: {X.shape}")
        print(f"Target Distribution: {y.value_counts().to_dict()}")
        
        print("\n✅ Data processing test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in data processing: {e}")
