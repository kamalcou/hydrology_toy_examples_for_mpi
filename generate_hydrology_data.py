"""
Generate synthetic hydrology data for the toy example.
Creates a CSV file with 50,000 records including SCS Curve Number parameters
for compute-heavy hydrologic calculations.
"""

import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate 50,000 synthetic data points
dataset_size = 50000

# Generate precipitation values (mm) - realistic range for daily precipitation
precipitation_mm = np.random.uniform(0, 100, dataset_size)

# Generate SCS Curve Numbers (40=forest, 65=grassland, 90=urban)
curve_numbers = np.random.randint(40, 95, dataset_size)

# Generate time of concentration (minutes) - watershed flow time
time_concentration = np.random.uniform(10, 120, dataset_size)

# Generate contributing watershed area (km²)
contributing_area = np.random.uniform(0.1, 50, dataset_size)

# Generate antecedent moisture condition (0-1, where 1 = saturated)
antecedent_moisture = np.random.uniform(0.3, 0.8, dataset_size)

# Create DataFrame with all parameters for SCS method
df = pd.DataFrame({
    'precipitation_mm': precipitation_mm,
    'curve_number': curve_numbers,
    'time_concentration': time_concentration,
    'contributing_area': contributing_area,
    'antecedent_moisture': antecedent_moisture
})

# Save to CSV
output_file = 'hydrology_data_50k.csv'
df.to_csv(output_file, index=False)

print(f"Generated {dataset_size:,} synthetic data points")
print(f"Saved to {output_file}")
print(f"\nData preview:")
print(df.head())
print(f"\nStatistics:")
print(f"Precipitation - Mean: {df['precipitation_mm'].mean():.2f} mm, Max: {df['precipitation_mm'].max():.2f} mm")
print(f"Curve Number - Mean: {df['curve_number'].mean():.0f}, Range: {df['curve_number'].min()}-{df['curve_number'].max()}")
print(f"Time of Concentration - Mean: {df['time_concentration'].mean():.2f} min, Max: {df['time_concentration'].max():.2f} min")
print(f"Contributing Area - Mean: {df['contributing_area'].mean():.2f} km², Max: {df['contributing_area'].max():.2f} km²")
print(f"Antecedent Moisture - Mean: {df['antecedent_moisture'].mean():.3f}, Max: {df['antecedent_moisture'].max():.3f}")