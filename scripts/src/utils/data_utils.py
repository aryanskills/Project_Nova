"""
Data Utils Module for Project Nova
==================================

Helper functions for dataset loading, saving, batch processing,
and general data manipulation.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import pandas as pd
import os
from typing import Optional

class DataUtils:
    @staticmethod
    def load_csv(file_path: str, index_col: Optional[str] = None) -> pd.DataFrame:
        """
        Load CSV file into a DataFrame.

        Args:
            file_path: Path to the CSV file.
            index_col: Column to set as index if any.

        Returns:
            Loaded DataFrame.
        """
        try:
            df = pd.read_csv(file_path, index_col=index_col)
            return df
        except Exception as e:
            print(f"Error loading CSV file {file_path}: {e}")
            raise

    @staticmethod
    def save_csv(df: pd.DataFrame, file_path: str, index: bool = False):
        """
        Save DataFrame to CSV file.

        Args:
            df: DataFrame to save.
            file_path: Destination file path.
            index: Whether to write row indices.
        """
        try:
            df.to_csv(file_path, index=index)
        except Exception as e:
            print(f"Error saving CSV file {file_path}: {e}")
            raise

    @staticmethod
    def ensure_dir_exists(directory: str):
        """
        Ensure a directory exists, create if missing.

        Args:
            directory: Path of the directory to check or create.
        """
        if not os.path.exists(directory):
            os.makedirs(directory)
