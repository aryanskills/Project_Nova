"""
Fairness Evaluation Script for Project Nova
==========================================

Loads trained models, evaluates them on test data, and generates comprehensive
fairness reports including demographic parity, equalized odds, and other metrics.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import sys
import os
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Add repo root and src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from data.data_processor import DataProcessor
from fairness.fairness_metrics import demographic_parity, equalized_odds, equalized_opportunity, calibration_difference

def load_trained_models(model_dir="models/trained_models"):
    """Load all trained models from directory"""
    models = {}
    model_dir = Path(model_dir)
    
    if not model_dir.exists():
        print(f"Model directory {model_dir} not found!")
        return models
    
    for model_file in model_dir.glob("*.pkl"):
        if "processor" in model_file.stem.lower():
            continue  # Skip processor files
        try:
            model_name = model_file.stem.replace("_model", "")
            models[model_name] = joblib.load(model_file)
            print(f"✅ Loaded {model_name} model")
        except Exception as e:
            print(f"❌ Failed to load {model_file}: {e}")

    
    return models

def evaluate_model_fairness(model, model_name, X, y_true, protected_groups, group_names):
    """Evaluate fairness metrics for a single model"""
    print(f"\n{'='*50}")
    print(f"Evaluating Fairness for {model_name}")
    print(f"{'='*50}")
    
    # Get predictions
    y_pred = model.predict(X)
    
    # Get prediction probabilities if available
    try:
        y_prob = model.predict_proba(X)[:, 1]
    except:
        y_prob = y_pred.astype(float)  # Use binary predictions if no probabilities
    
    fairness_results = {}
    
    # Evaluate for each protected group
    for group_name, protected_group in protected_groups.items():
        print(f"\n📊 Protected Attribute: {group_name}")
        print(f"Group Distribution: {protected_group.value_counts().to_dict()}")
        
        # Calculate fairness metrics
        try:
            dp = demographic_parity(y_true, y_pred, protected_group)
            eo = equalized_odds(y_true, y_pred, protected_group)
            eop = equalized_opportunity(y_true, y_pred, protected_group)
            cal_diff = calibration_difference(y_true, y_prob, protected_group)
            
            metrics = {
                'demographic_parity': dp,
                'equalized_odds': eo,
                'equalized_opportunity': eop,
                'calibration_difference': cal_diff
            }
            
            fairness_results[group_name] = metrics
            
            # Print results
            print(f"  Demographic Parity Diff:     {dp:.4f}")
            print(f"  Equalized Odds Diff:         {eo:.4f}")
            print(f"  Equalized Opportunity Diff:  {eop:.4f}")
            print(f"  Calibration Difference:      {cal_diff:.4f}")
            
            # Fairness assessment
            fairness_threshold = 0.1  # 10% difference threshold
            
            fairness_status = {}
            for metric_name, value in metrics.items():
                if value <= fairness_threshold:
                    fairness_status[metric_name] = "✅ FAIR"
                else:
                    fairness_status[metric_name] = "⚠️ BIASED"
            
            print(f"\n  Fairness Assessment (threshold: {fairness_threshold}):")
            for metric_name, status in fairness_status.items():
                print(f"    {metric_name}: {status}")
                
        except Exception as e:
            print(f"❌ Error calculating fairness metrics for {group_name}: {e}")
            fairness_results[group_name] = {"error": str(e)}
    
    return fairness_results

def generate_fairness_report(all_results, output_path="reports/fairness_evaluation_report.txt"):
    """Generate comprehensive fairness report"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("PROJECT NOVA - FAIRNESS EVALUATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write("Team: Professional Winners\n")
        f.write("Members: Aryan Singh, Arnavv Agnihotri\n")
        f.write("College: Birla Institute of Technology, Mesra\n\n")
        
        for model_name, model_results in all_results.items():
            f.write(f"\n{model_name.upper()} MODEL FAIRNESS EVALUATION\n")
            f.write("-" * 40 + "\n")
            
            for group_name, metrics in model_results.items():
                f.write(f"\nProtected Attribute: {group_name}\n")
                
                if isinstance(metrics, dict):
                    if "error" in metrics:
                        f.write(f"  Error: {metrics['error']}\n")
                    else:
                        for metric_name, value in metrics.items():
                            f.write(f"  {metric_name}: {value:.4f}\n")
                else:
                    # Handle the case where metrics is a string or unexpected type
                    f.write(f"  {metrics}\n")
        
        f.write(f"\n\nReport generated on: {pd.Timestamp.now()}\n")
    
    print(f"\n📄 Detailed report saved to: {output_path}")


def main():
    print("🚀 Starting Fairness Evaluation for Project Nova")
    print("=" * 60)
    
    # Load and process data (prefer held-out test split if available)
    test_path = "data/Project_Nova_GrabHack2025/data/processed/test_data.csv"
    data_path = test_path if os.path.exists(test_path) else "data/raw/simulated_grab_partners.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found at {data_path}")
        return
    
    print(f"📂 Loading data from {data_path}")
    df = pd.read_csv(data_path)
    print(f"📊 Data shape: {df.shape}")
    
    # Load fitted processor saved during training
    processor_path = "models/trained_models/data_processor.pkl"
    if os.path.exists(processor_path):
        processor = joblib.load(processor_path)
    else:
        processor = DataProcessor()
    X, y, partner_ids = processor.process_data_pipeline(df, fit=False)
    
    # Define protected groups from raw DataFrame (excluded from model features)
    protected_cols = [c for c in ['gender', 'age_group', 'city', 'education_level'] if c in df.columns]
    protected_groups = {col: df[col] for col in protected_cols}
    
    # Load trained models
    models = load_trained_models()
    
    if not models:
        print("❌ No trained models found! Please run training script first.")
        return
    
    # Evaluate fairness for each model
    all_results = {}
    
    for model_name, model in models.items():
        try:
            results = evaluate_model_fairness(
                model, model_name, X, y, protected_groups, 
                group_names=list(protected_groups.keys())
            )
            all_results[model_name] = results
        except Exception as e:
            print(f"❌ Error evaluating {model_name}: {e}")
            all_results[model_name] = {"error": str(e)}
    
    # Generate report
    generate_fairness_report(all_results, output_path="scripts/reports/fairness_evaluation_report.txt")
    
    print(f"\n🎉 Fairness evaluation completed for {len(models)} models!")
    print("=" * 60)

if __name__ == "__main__":
    main()
