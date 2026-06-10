import pandas as pd
import numpy as np
import random
import os

os.makedirs('Project_Nova_GrabHack2025/data/raw', exist_ok=True)
os.makedirs('Project_Nova_GrabHack2025/data/processed', exist_ok=True)
os.makedirs('Project_Nova_GrabHack2025/data/external', exist_ok=True)


np.random.seed(42)
random.seed(42)

n_samples = 50000

# Categorical features
partner_types = np.random.choice(['driver', 'delivery', 'merchant'], n_samples, p=[0.45, 0.35, 0.20])
cities = np.random.choice(['Singapore', 'Jakarta', 'Manila', 'Bangkok', 'Kuala Lumpur', 'Ho Chi Minh City'], n_samples)
genders = np.random.choice(['male', 'female', 'other'], n_samples, p=[0.65, 0.33, 0.02])
age_groups = np.random.choice(['18-25', '26-35', '36-45', '46-55', '56+'], n_samples)
education_levels = np.random.choice(['primary', 'secondary', 'diploma', 'bachelor', 'master'], n_samples, p=[0.10, 0.25, 0.30, 0.30, 0.05])
marital_statuses = np.random.choice(['single', 'married', 'divorced', 'widowed'], n_samples)

vehicle_types = []
service_types = []

for pt in partner_types:
    if pt == 'driver':
        vehicle_types.append(np.random.choice(['car', 'motorcycle'], p=[0.7, 0.3]))
        service_types.append(np.random.choice(['GrabCar', 'GrabBike'], p=[0.8, 0.2]))
    elif pt == 'delivery':
        vehicle_types.append(np.random.choice(['motorcycle', 'bicycle'], p=[0.8, 0.2]))
        service_types.append(np.random.choice(['GrabFood', 'GrabExpress'], p=[0.7, 0.3]))
    else:
        vehicle_types.append('none')
        service_types.append(np.random.choice(['GrabFood', 'GrabMart'], p=[0.6, 0.4]))

vehicle_types = np.array(vehicle_types)
service_types = np.array(service_types)

account_age_months = np.random.gamma(2,8,n_samples).clip(1,72).astype(int)

# Numerical features and logic (simulate realistic values)
base_earnings = np.random.gamma(2, 1000, n_samples)
earnings_multiplier = np.where(partner_types=='driver', 1.2, np.where(partner_types=='delivery', 0.9, 1.4))
city_multiplier = np.where(cities == 'Singapore', 1.5,
                  np.where(cities == 'Jakarta', 0.8,
                  np.where(cities == 'Manila', 0.7,
                  np.where(cities == 'Bangkok', 0.8,
                  np.where(cities == 'Kuala Lumpur', 1.0, 0.9)))))
experience_multiplier = 1 + (account_age_months / 72) * 0.5
monthly_earnings = base_earnings * earnings_multiplier * city_multiplier * experience_multiplier
monthly_earnings = np.clip(monthly_earnings, 800, 8000)

base_trip_freq = np.random.poisson(25, n_samples)
trip_freq_multiplier = np.where(partner_types == 'driver', 1.0, np.where(partner_types=='delivery', 1.5, 0.6))
trip_frequency = (base_trip_freq * trip_freq_multiplier * (monthly_earnings/3000)).clip(5, 120).astype(int)

avg_rating = (np.random.beta(8, 1.5, n_samples) * 2.5 + 2.5).clip(2.5, 5.0)

base_completion = np.random.beta(9, 1.5, n_samples)
completion_rate = (base_completion * (0.8 + 0.2 * (avg_rating-2.5)/2.5)).clip(0.75, 1.0)

base_distance = np.random.gamma(2, 5, n_samples)
distance_multiplier = np.where(service_types == 'GrabCar', 1.5,
                      np.where(service_types == 'GrabBike', 1.2,
                      np.where(service_types == 'GrabFood', 0.8, 1.0)))
avg_trip_distance = (base_distance * distance_multiplier).clip(2.0, 50.0)

peak_hours_ratio = (np.random.beta(2, 3, n_samples) * 0.7 + 0.1).clip(0.1, 0.8)

base_active_days = np.random.poisson(5, n_samples)
active_days_correlation = (trip_frequency/60) + (monthly_earnings/4000)
weekly_active_days = np.clip(base_active_days + active_days_correlation, 2,7).astype(int)

complaint_prob = (5 - avg_rating) / 2.5
customer_complaints = np.random.poisson(complaint_prob *3, n_samples).clip(0,15).astype(int)

base_bonus = np.random.beta(2,5, n_samples) * 0.5
performance_multiplier = (avg_rating - 2.5) / 2.5 * (completion_rate - 0.75)/0.25
bonus_earnings_ratio = (base_bonus * performance_multiplier).clip(0.0, 0.5)

earnings_cv = np.random.gamma(1, 0.15, n_samples)
earnings_stability_score = (1 - earnings_cv).clip(0,1)

customer_satisfaction_index = ((avg_rating/5) * (1 - (customer_complaints/15))).clip(0,1)

engagement_components = [trip_frequency/120, weekly_active_days/7, completion_rate]
platform_engagement_score = np.mean(engagement_components, axis=0).clip(0,1)

risk_components = [
    customer_complaints / 15,
    1 - completion_rate,
    (5 - avg_rating)/2.5
]
risk_behavior_score = np.mean(risk_components, axis=0).clip(0,1)

base_default_prob = 0.15

risk_factors = (
    (monthly_earnings < 1500) * 0.08 +
    (risk_behavior_score > 0.3) * 0.06 +
    (earnings_stability_score < 0.3) * 0.05 +
    (account_age_months < 6) * 0.04 +
    (customer_complaints > 5) * 0.03 +
    (completion_rate < 0.85) * 0.03
)

protective_factors = (
    (monthly_earnings > 4000) * 0.06 +
    (avg_rating > 4.5) * 0.04 +
    (account_age_months > 24) * 0.03 +
    (platform_engagement_score > 0.8) * 0.03 +
    (earnings_stability_score > 0.7) * 0.02
)

default_probability = (base_default_prob + risk_factors - protective_factors).clip(0.02, 0.40)

credit_default = np.random.binomial(1, default_probability, n_samples)

data = {
    'partner_id': ['GRAB_' + str(i).zfill(8) for i in range(1, n_samples +1)],
    'partner_type': partner_types,
    'city': cities,
    'gender': genders,
    'age_group': age_groups,
    'education_level': education_levels,
    'marital_status': marital_statuses,
    'vehicle_type': vehicle_types,
    'service_type': service_types,
    'account_age_months': account_age_months,
    'monthly_earnings': monthly_earnings.round(2),
    'trip_frequency': trip_frequency,
    'avg_rating': avg_rating.round(2),
    'completion_rate': completion_rate.round(3),
    'avg_trip_distance': avg_trip_distance.round(2),
    'peak_hours_ratio': peak_hours_ratio.round(3),
    'weekly_active_days': weekly_active_days,
    'customer_complaints': customer_complaints,
    'bonus_earnings_ratio': bonus_earnings_ratio.round(3),
    'earnings_stability_score': earnings_stability_score.round(3),
    'customer_satisfaction_index': customer_satisfaction_index.round(3),
    'platform_engagement_score': platform_engagement_score.round(3),
    'risk_behavior_score': risk_behavior_score.round(3),
    'credit_default': credit_default,
}

df = pd.DataFrame(data)

df.to_csv('Project_Nova_GrabHack2025/data/raw/simulated_grab_partners.csv', index=False)
print(f"Simulated dataset created with shape: {df.shape}")
