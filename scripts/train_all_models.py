"""
Training Script for Project Nova
================================

Loads the generated dataset, processes it, trains several credit scoring models,
and saves them for later use.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import sys
import os

# Add absolute path to src directory to sys.path for module resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import pandas as pd
from src.data.data_processor import DataProcessor

# Example models; add/modify as needed
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
# Add more model imports here...

from models import model_trainer

def main():
    # Paths
    data_path = "data/raw/simulated_grab_partners.csv"
    model_dir = "models/trained_models"
    os.makedirs(model_dir, exist_ok=True)

    # Load raw data
    df = pd.read_csv(data_path)
    print(f"Loaded data shape: {df.shape}")

    # Data processing pipeline
    processor = DataProcessor()
    X, y, partner_ids = processor.process_data_pipeline(df, fit=True)
    print("Features used for training:", X.columns.tolist())

    # --- Save the fitted processor for API inference ---
    import joblib
    processor_save_path = os.path.join(model_dir, "data_processor.pkl")
    joblib.dump(processor, processor_save_path)
    print(f"DataProcessor saved to {processor_save_path}")

    print("Training models...")

    # List of (name, model instance) tuples
    model_list = [
        ("LogisticRegression", LogisticRegression(max_iter=250)),
        ("RandomForest", RandomForestClassifier(n_estimators=100)),
        # Add more models here...
    ]

    trained_models = {}

    for name, model in model_list:
        print(f"Training {name}...")
        trainer = model_trainer.ModelTrainer(model)
        trainer.train(X, y)
        trained_models[name] = trainer.model

        # Optionally, save the trained model:
        model_save_path = os.path.join(model_dir, f"{name}_model.pkl")
        joblib.dump(trainer.model, model_save_path)
        print(f"{name} model saved to {model_save_path}")

    print("All models trained and saved.")

if __name__ == "__main__":
    main()
