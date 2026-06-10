"""
Data Generation Script for Project Nova
=======================================

Creates a synthetic credit scoring dataset with protected attributes for
model training, fairness testing, and explainability demos.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import numpy as np
import pandas as pd
import os

def generate_credit_data(num_samples=10000, random_state=42):
    np.random.seed(random_state)
    
    # Generate features
    age = np.random.randint(18, 70, size=num_samples)
    income = np.random.normal(50000, 15000, size=num_samples).clip(min=0)
    loan_amount = np.random.normal(15000, 7000, size=num_samples).clip(min=1000)
    credit_history_length = np.random.randint(0, 40, size=num_samples)
    num_credit_lines = np.random.randint(1, 10, size=num_samples)
    
    # Protected attribute (e.g., gender: 0=female, 1=male)
    gender = np.random.binomial(1, 0.5, size=num_samples)
    
    # Generate target with some bias: higher income & longer history = less default risk
    base_default_prob = 0.3 - (income / 200000) - (credit_history_length / 200)
    gender_bias = (gender == 0) * 0.05  # Slightly higher default probability for females initially
    
    default_prob = base_default_prob + gender_bias
    default_prob = np.clip(default_prob, 0, 1)
    
    defaulted = np.random.binomial(1, default_prob)
    
    # Construct DataFrame
    df = pd.DataFrame({
        "age": age,
        "income": income,
        "loan_amount": loan_amount,
        "credit_history_length": credit_history_length,
        "num_credit_lines": num_credit_lines,
        "gender": gender,
        "defaulted": defaulted
    })
    
    return df

def main():
    data_dir = "data/raw"
    os.makedirs(data_dir, exist_ok=True)
    
    df = generate_credit_data()
    file_path = os.path.join(data_dir, "simulated_grab_partners.csv")
    df.to_csv(file_path, index=False)
    print(f"Generated synthetic data saved to {file_path}")

if __name__ == "__main__":
    main()
