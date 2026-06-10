"""
Model Utils Module for Project Nova
===================================

Helper functions for saving, loading, and inspecting machine learning models.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import joblib
import os

class ModelUtils:
    @staticmethod
    def save_model(model, file_path: str):
        """
        Save a model to disk using joblib.

        Args:
            model: The machine learning model object.
            file_path: Filename or path where to save the model.
        """
        directory = os.path.dirname(file_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        try:
            joblib.dump(model, file_path)
        except Exception as e:
            print(f"Error saving model to {file_path}: {e}")
            raise

    @staticmethod
    def load_model(file_path: str):
        """
        Load a model from disk.

        Args:
            file_path: Path to the saved model file.

        Returns:
            Loaded model object.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Model file not found: {file_path}")
        try:
            model = joblib.load(file_path)
            return model
        except Exception as e:
            print(f"Error loading model from {file_path}: {e}")
            raise

    @staticmethod
    def model_summary(model):
        """
        Print summary information about a model.

        Args:
            model: The model object.
        """
        try:
            print(f"Model type: {type(model)}")
            if hasattr(model, 'get_params'):
                print("Parameters:")
                print(model.get_params())
            else:
                print("No parameters method available for this model.")
        except Exception as e:
            print(f"Error summarizing model: {e}")
