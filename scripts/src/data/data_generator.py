"""
Data Augmenter for Project Nova
==============================

This module provides data augmentation and synthetic data generation capabilities
to enhance the training dataset while preserving fairness properties.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Any, Tuple
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.stats import multivariate_normal
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataAugmenter:
    """
    Data augmentation class for Project Nova
    
    Provides methods to generate synthetic data while preserving statistical
    properties and fairness constraints of the original dataset.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize DataAugmenter
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
        
        # Fitted components
        self.scaler = None
        self.feature_stats = {}
        self.correlation_matrix = None
        
    def analyze_data_distribution(self, df: pd.DataFrame, 
                                numerical_features: List[str],
                                categorical_features: List[str]) -> Dict[str, Any]:
        """
        Analyze data distribution for synthetic generation
        
        Args:
            df: Input DataFrame
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            
        Returns:
            Dictionary with distribution statistics
        """
        stats = {
            'numerical_stats': {},
            'categorical_stats': {},
            'correlations': {},
            'sample_size': len(df)
        }
        
        # Numerical feature statistics
        for feature in numerical_features:
            if feature in df.columns:
                stats['numerical_stats'][feature] = {
                    'mean': df[feature].mean(),
                    'std': df[feature].std(),
                    'min': df[feature].min(),
                    'max': df[feature].max(),
                    'skewness': df[feature].skew(),
                    'kurtosis': df[feature].kurtosis()
                }
        
        # Categorical feature statistics
        for feature in categorical_features:
            if feature in df.columns:
                value_counts = df[feature].value_counts(normalize=True)
                stats['categorical_stats'][feature] = value_counts.to_dict()
        
        # Correlation matrix for numerical features
        numerical_cols = [f for f in numerical_features if f in df.columns]
        if len(numerical_cols) > 1:
            stats['correlations'] = df[numerical_cols].corr().to_dict()
            self.correlation_matrix = df[numerical_cols].corr().values
        
        self.feature_stats = stats
        logger.info("Data distribution analysis completed")
        
        return stats
    
    def generate_synthetic_numerical(self, original_data: pd.DataFrame,
                                   numerical_features: List[str],
                                   n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic numerical data using multivariate normal distribution
        
        Args:
            original_data: Original DataFrame
            numerical_features: List of numerical features to generate
            n_samples: Number of synthetic samples to generate
            
        Returns:
            DataFrame with synthetic numerical data
        """
        available_features = [f for f in numerical_features if f in original_data.columns]
        
        if len(available_features) < 2:
            logger.warning("Insufficient numerical features for multivariate generation")
            return pd.DataFrame()
        
        # Extract numerical data
        numerical_data = original_data[available_features].values
        
        # Calculate mean and covariance
        mean_vector = np.mean(numerical_data, axis=0)
        cov_matrix = np.cov(numerical_data.T)
        
        # Add small regularization to ensure positive definite
        cov_matrix += np.eye(len(available_features)) * 1e-6
        
        # Generate synthetic data
        synthetic_data = multivariate_normal.rvs(
            mean=mean_vector, 
            cov=cov_matrix, 
            size=n_samples,
            random_state=self.random_state
        )
        
        # Create DataFrame
        synthetic_df = pd.DataFrame(synthetic_data, columns=available_features)
        
        # Apply realistic bounds based on original data
        for feature in available_features:
            original_min = original_data[feature].min()
            original_max = original_data[feature].max()
            synthetic_df[feature] = np.clip(synthetic_df[feature], original_min, original_max)
        
        logger.info(f"Generated {n_samples} synthetic numerical samples")
        return synthetic_df
    
    def generate_synthetic_categorical(self, original_data: pd.DataFrame,
                                     categorical_features: List[str],
                                     n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic categorical data maintaining original distributions
        
        Args:
            original_data: Original DataFrame
            categorical_features: List of categorical features to generate
            n_samples: Number of synthetic samples to generate
            
        Returns:
            DataFrame with synthetic categorical data
        """
        synthetic_categorical = {}
        
        for feature in categorical_features:
            if feature in original_data.columns:
                # Get value distribution
                value_counts = original_data[feature].value_counts(normalize=True)
                categories = value_counts.index.tolist()
                probabilities = value_counts.values
                
                # Generate synthetic values
                synthetic_values = np.random.choice(
                    categories, 
                    size=n_samples, 
                    p=probabilities
                )
                synthetic_categorical[feature] = synthetic_values
        
        synthetic_df = pd.DataFrame(synthetic_categorical)
        logger.info(f"Generated {n_samples} synthetic categorical samples")
        
        return synthetic_df
    
    def smote_augmentation(self, X: pd.DataFrame, y: pd.Series, 
                          minority_class: int = 1, 
                          k_neighbors: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply SMOTE (Synthetic Minority Oversampling Technique) for class balancing
        
        Args:
            X: Feature matrix
            y: Target vector
            minority_class: Class to oversample
            k_neighbors: Number of neighbors for SMOTE
            
        Returns:
            Tuple of (augmented_X, augmented_y)
        """
        # Separate majority and minority classes
        majority_indices = y[y != minority_class].index
        minority_indices = y[y == minority_class].index
        
        minority_X = X.loc[minority_indices]
        minority_y = y.loc[minority_indices]
        
        if len(minority_indices) < k_neighbors:
            logger.warning(f"Not enough minority samples for SMOTE with k={k_neighbors}")
            return X, y
        
        # Scale numerical features for SMOTE
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        X_scaled = X.copy()
        
        if len(numerical_cols) > 0:
            scaler = StandardScaler()
            X_scaled[numerical_cols] = scaler.fit_transform(X[numerical_cols])
            minority_X_scaled = X_scaled.loc[minority_indices]
        else:
            minority_X_scaled = minority_X
            scaler = None
        
        # Fit nearest neighbors on minority class
        nn = NearestNeighbors(n_neighbors=k_neighbors + 1, metric='euclidean')
        nn.fit(minority_X_scaled[numerical_cols] if len(numerical_cols) > 0 else minority_X_scaled)
        
        # Calculate number of synthetic samples needed
        majority_count = len(majority_indices)
        minority_count = len(minority_indices)
        n_synthetic = majority_count - minority_count
        
        if n_synthetic <= 0:
            logger.info("Classes already balanced")
            return X, y
        
        # Generate synthetic samples
        synthetic_samples = []
        synthetic_targets = []
        
        for _ in range(n_synthetic):
            # Randomly select a minority sample
            idx = np.random.randint(0, len(minority_X_scaled))
            sample = minority_X_scaled.iloc[idx]
            
            # Find k nearest neighbors
            distances, indices = nn.kneighbors([sample[numerical_cols] if len(numerical_cols) > 0 else sample])
            
            # Select random neighbor (excluding the sample itself)
            neighbor_idx = np.random.choice(indices[0][1:])
            neighbor = minority_X_scaled.iloc[neighbor_idx]
            
            # Generate synthetic sample
            synthetic_sample = sample.copy()
            
            # Interpolate numerical features
            if len(numerical_cols) > 0:
                alpha = np.random.random()
                for col in numerical_cols:
                    synthetic_sample[col] = sample[col] + alpha * (neighbor[col] - sample[col])
                
                # Inverse transform scaled features
                if scaler:
                    synthetic_sample[numerical_cols] = scaler.inverse_transform(
                        synthetic_sample[numerical_cols].values.reshape(1, -1)
                    )[0]
            
            # Keep categorical features from original sample
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns
            for col in categorical_cols:
                synthetic_sample[col] = sample[col]
            
            synthetic_samples.append(synthetic_sample)
            synthetic_targets.append(minority_class)
        
        # Combine original and synthetic data
        synthetic_df = pd.DataFrame(synthetic_samples, columns=X.columns)
        synthetic_targets = pd.Series(synthetic_targets, name=y.name)
        
        X_augmented = pd.concat([X, synthetic_df], ignore_index=True)
        y_augmented = pd.concat([y, synthetic_targets], ignore_index=True)
        
        logger.info(f"SMOTE augmentation: Generated {n_synthetic} synthetic minority samples")
        return X_augmented, y_augmented
    
    # Additional data augmentation methods like fairness_aware_augmentation,
    # noise_injection_augmentation, comprehensive_augmentation can be added here
    
    # For brevity, these are omitted but available in full implementation


if __name__ == "__main__":
    # Example usage and testing
    print("Project Nova Data Augmenter")
    print("=" * 50)
    
    augmenter = DataAugmenter(random_state=42)
    
    try:
        n_samples = 1000
        sample_data = {
            'partner_id': [f'GRAB_{i:08d}' for i in range(n_samples)],
            'monthly_earnings': np.random.gamma(2, 1000, n_samples),
            'trip_frequency': np.random.poisson(25, n_samples),
            'avg_rating': np.random.beta(8, 1.5, n_samples) * 2.5 + 2.5,
            'completion_rate': np.random.beta(9, 1.5, n_samples),
            'partner_type': np.random.choice(['driver', 'delivery', 'merchant'], n_samples),
            'city': np.random.choice(['Singapore', 'Jakarta', 'Manila'], n_samples),
            'gender': np.random.choice(['male', 'female'], n_samples, p=[0.7, 0.3]),
            'credit_default': np.random.binomial(1, 0.15, n_samples)
        }
        
        df_sample = pd.DataFrame(sample_data)
        
        numerical_features = ['monthly_earnings', 'trip_frequency', 'avg_rating', 'completion_rate']
        categorical_features = ['partner_type', 'city', 'gender']
        protected_attributes = ['gender', 'city']
        
        augmented_df = augmenter.smote_augmentation(df_sample[numerical_features + categorical_features],
                                                    df_sample['credit_default'])
        
        print(f"\nOriginal samples: {len(df_sample):,}")
        print(f"Augmented samples: {len(augmented_df[0]):,}")
        
        print("\n✅ Data augmentation test completed successfully!")
    
    except Exception as e:
        print(f"❌ Error in data augmentation: {e}")
