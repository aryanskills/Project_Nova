"""
Feature Engineer for Project Nova
================================

This module provides advanced feature engineering capabilities for the Grab 
partner credit scoring dataset, including derived feature creation, feature 
selection, and domain-specific transformations.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Any
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Advanced feature engineering class for Project Nova
    
    Creates domain-specific derived features, performs feature selection,
    and generates interaction features for improved credit scoring model performance.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize FeatureEngineer
        
        Args:
            config: Configuration dictionary with feature engineering parameters
        """
        self.config = config or {}
        self.derived_features = []
        self.selected_features = []
        self.feature_importance = {}
        
        # Feature engineering parameters
        self.polynomial_degree = self.config.get('polynomial_degree', 2)
        self.select_k_best = self.config.get('select_k_best', 20)
    
    def create_earnings_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create earnings-related derived features
        
        Args:
            df: DataFrame with earnings data
            
        Returns:
            DataFrame with new earnings features
        """
        df_features = df.copy()
        
        # Earnings per trip
        if 'monthly_earnings' in df.columns and 'trip_frequency' in df.columns:
            df_features['earnings_per_trip'] = df['monthly_earnings'] / (df['trip_frequency'] * 4 + 1e-6)
        
        # Earnings efficiency (earnings per hour estimation)
        if 'monthly_earnings' in df.columns and 'weekly_active_days' in df.columns:
            estimated_hours = df['weekly_active_days'] * 8 * 4  # 8 hours per day, 4 weeks
            df_features['earnings_per_hour'] = df['monthly_earnings'] / (estimated_hours + 1e-6)
        
        # Peak earnings ratio
        if 'bonus_earnings_ratio' in df.columns and 'peak_hours_ratio' in df.columns:
            df_features['peak_earnings_efficiency'] = (
                df['bonus_earnings_ratio'] / (df['peak_hours_ratio'] + 1e-6)
            )
        
        logger.info("Created earnings-related features")
        return df_features
    
    def create_performance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create performance-related derived features
        
        Args:
            df: DataFrame with performance data
            
        Returns:
            DataFrame with new performance features
        """
        df_features = df.copy()
        
        # Overall performance score
        if all(col in df.columns for col in ['avg_rating', 'completion_rate', 'customer_complaints']):
            rating_norm = (df['avg_rating'] - 1) / 4
            completion_norm = df['completion_rate']
            complaint_norm = 1 - (df['customer_complaints'] / df['customer_complaints'].max())
            
            df_features['overall_performance_score'] = (
                rating_norm * 0.4 + completion_norm * 0.4 + complaint_norm * 0.2
            )
        
        logger.info("Created performance-related features")
        return df_features
    
    def create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create behavioral pattern features
        
        Args:
            df: DataFrame with behavioral data
            
        Returns:
            DataFrame with new behavioral features
        """
        df_features = df.copy()
        
        if 'weekly_active_days' in df.columns and 'trip_frequency' in df.columns:
            df_features['activity_intensity'] = df['trip_frequency'] / (df['weekly_active_days'] + 1e-6)
        
        if 'peak_hours_ratio' in df.columns:
            df_features['work_pattern'] = pd.cut(
                df['peak_hours_ratio'],
                bins=[0, 0.3, 0.6, 1.0],
                labels=['Off_Peak_Focused', 'Balanced', 'Peak_Focused']
            ).astype(str)
        
        logger.info("Created behavioral pattern features")
        return df_features
    
    def create_interaction_features(self, df: pd.DataFrame, 
                                  feature_pairs: List = None) -> pd.DataFrame:
        """
        Create interaction features between important variables
        
        Args:
            df: DataFrame with features
            feature_pairs: List of feature pairs to create interactions for
            
        Returns:
            DataFrame with interaction features
        """
        df_features = df.copy()
        
        if feature_pairs is None:
            feature_pairs = [
                ('monthly_earnings', 'trip_frequency'),
                ('avg_rating', 'completion_rate'),
                ('account_age_months', 'earnings_stability_score'),
                ('platform_engagement_score', 'customer_satisfaction_index'),
                ('peak_hours_ratio', 'weekly_active_days')
            ]
        
        for feature1, feature2 in feature_pairs:
            if feature1 in df.columns and feature2 in df.columns:
                interaction_name = f"{feature1}_x_{feature2}"
                df_features[interaction_name] = df[feature1] * df[feature2]
        
        logger.info(f"Created interaction features for {len(feature_pairs)} feature pairs")
        return df_features
    
    def create_polynomial_features(self, df: pd.DataFrame, 
                                 numerical_features: List[str]) -> pd.DataFrame:
        """
        Create polynomial features for numerical variables
        
        Args:
            df: DataFrame with numerical features
            numerical_features: List of numerical feature names
            
        Returns:
            DataFrame with polynomial features
        """
        df_features = df.copy()
        available_features = [f for f in numerical_features if f in df.columns]
        
        if len(available_features) >= 2:
            poly = PolynomialFeatures(degree=self.polynomial_degree, include_bias=False, interaction_only=True)
            poly_array = poly.fit_transform(df[available_features])
            poly_feature_names = poly.get_feature_names_out(available_features)
            
            new_features = poly_feature_names[len(available_features):]
            poly_df = pd.DataFrame(poly_array[:, len(available_features):], columns=new_features, index=df.index)
            
            df_features = pd.concat([df_features, poly_df], axis=1)
            logger.info(f"Created {len(new_features)} polynomial features")
        
        return df_features
    
    def select_features_statistical(self, X: pd.DataFrame, y: pd.Series, 
                                  method: str = 'f_classif') -> List[str]:
        """
        Select features using statistical methods
        
        Args:
            X: Feature matrix
            y: Target vector
            method: Statistical method ('f_classif', 'mutual_info')
            
        Returns:
            List of selected feature names
        """
        if method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=self.select_k_best)
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=self.select_k_best)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        feature_scores = dict(zip(X.columns, selector.scores_))
        self.feature_importance = dict(sorted(feature_scores.items(), key=lambda x: x[1], reverse=True))
        
        logger.info(f"Selected {len(selected_features)} features using {method}")
        return selected_features


if __name__ == "__main__":
    print("Project Nova Feature Engineer")
    print("=" * 50)
    
    feature_engineer = FeatureEngineer()
    
    try:
        sample_data = {
            'monthly_earnings': np.random.gamma(2, 1000, 1000),
            'trip_frequency': np.random.poisson(25, 1000),
            'avg_rating': np.random.beta(8, 1.5, 1000) * 2.5 + 2.5,
            'completion_rate': np.random.beta(9, 1.5, 1000),
            'account_age_months': np.random.gamma(2, 8, 1000).astype(int),
            'customer_complaints': np.random.poisson(2, 1000),
            'platform_engagement_score': np.random.beta(3, 2, 1000),
            'city': np.random.choice(['Singapore', 'Jakarta', 'Manila'], 1000),
            'partner_type': np.random.choice(['driver', 'delivery', 'merchant'], 1000)
        }
        
        df_sample = pd.DataFrame(sample_data)
        
        df_engineered = feature_engineer.create_earnings_features(df_sample)
        df_engineered = feature_engineer.create_performance_features(df_engineered)
        df_engineered = feature_engineer.create_behavioral_features(df_engineered)
        df_engineered = feature_engineer.create_interaction_features(df_engineered)
        
        print(f"\nOriginal features: {len(df_sample.columns)}")
        print(f"Engineered features: {len(df_engineered.columns)}")
        
        new_features = set(df_engineered.columns) - set(df_sample.columns)
        print(f"Sample new features: {list(new_features)[:10]}")
        
        print("\n✅ Feature engineering test completed successfully!")
    except Exception as e:
        print(f"❌ Error in feature engineering: {e}")
