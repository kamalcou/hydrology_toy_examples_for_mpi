"""
Hydrology Toy Example - SCS Curve Number Runoff Calculation
Demonstrates the SCS Curve Number method for runoff estimation with intensive computations.
"""

import pandas as pd
import numpy as np
import time


def scs_runoff(P, CN):
    """
    Calculate surface runoff using SCS Curve Number method.
    
    Equation: Q = (P - Ia)² / (P - Ia + S), where Ia = 0.2 * S
    
    Parameters
    ----------
    P : float
        Rainfall depth (mm)
    CN : int
        Curve Number (e.g. 40=forest, 65=grassland, 90=urban)
    
    Returns
    -------
    Q : float
        Direct runoff depth (mm)
    """
    S = (25400 / CN) - 254   # max retention (mm)
    Ia = 0.2 * S              # initial abstraction
    if P <= Ia:
        return 0.0
    return (P - Ia)**2 / (P - Ia + S)


def clark_routing(runoff, time_concentration, duration_step=1):
    """
    Apply Clark's time-area method for runoff routing (compute-heavy operation).
    Simulates streamflow translation through a watershed.
    
    Parameters
    ----------
    runoff : float
        Direct runoff depth (mm)
    time_concentration : float
        Time of concentration (minutes)
    duration_step : float
        Time step duration (minutes)
    
    Returns
    -------
    float
        Routed discharge contribution
    """
    # Simulate routing through multiple reaches
    routed = runoff
    num_reaches = max(2, int(time_concentration / duration_step))
    
    for i in range(num_reaches):
        # Storage routing calculation
        storage_coeff = time_concentration / num_reaches
        routed = routed * (1 - np.exp(-duration_step / storage_coeff))
    
    return routed


def baseflow_separation(total_runoff, antecedent_moisture=0.5):
    """
    Separate baseflow from total runoff using exponential decay method.
    Compute-heavy operation that iterates multiple recession curves.
    
    Parameters
    ----------
    total_runoff : float
        Total runoff depth (mm)
    antecedent_moisture : float
        Antecedent moisture condition (0-1)
    
    Returns
    -------
    tuple
        (direct_runoff, baseflow, recession_index)
    """
    # Simulate multiple recession curve iterations
    recession_constant = 0.95 - (antecedent_moisture * 0.3)
    
    direct_runoff = total_runoff * (1 - antecedent_moisture)
    baseflow = total_runoff * antecedent_moisture
    
    # Iterative recession calculation
    recession_index = 0.0
    for day in range(1, 31):  # 30-day recession
        recession_index += baseflow * (recession_constant ** day)
    
    return direct_runoff, baseflow, recession_index


def calculate_peak_discharge(runoff, contributing_area_sqkm, time_concentration):
    """
    Calculate peak discharge using rational method with intensity.
    Uses nested computations to increase computational load.
    
    Parameters
    ----------
    runoff : float
        Direct runoff depth (mm)
    contributing_area_sqkm : float
        Contributing watershed area (km²)
    time_concentration : float
        Time of concentration (minutes)
    
    Returns
    -------
    float
        Peak discharge (m³/s)
    """
    # Rainfall intensity approximation
    intensity = 100 / (time_concentration + 10) ** 0.7
    
    # Convert units and calculate peak
    area_m2 = contributing_area_sqkm * 1e6
    runoff_m3 = (runoff / 1000) * area_m2
    
    # Time distribution computation
    peak_factor = 0.0
    for t in np.linspace(0, time_concentration, 50):
        peak_factor += np.sin(np.pi * t / time_concentration) * intensity / 50
    
    return (runoff_m3 * peak_factor) / (time_concentration * 60)


def main():
    """Run compute-heavy SCS runoff calculation on 50k dataset."""
    print("=" * 60)
    print("Hydrology Toy Example - SCS Curve Number Calculation")
    print("=" * 60)
    
    # Read the 50k synthetic data from CSV
    input_file = 'hydrology_data_50k.csv'
    print(f"\nReading data from {input_file}...")
    
    start_time = time.time()
    df = pd.read_csv(input_file)
    read_time = time.time() - start_time
    
    print(f"Loaded {len(df):,} data points in {read_time:.4f} seconds")
    print(f"\nData preview:")
    print(df.head())
    
    # Calculate runoff using SCS Curve Number method
    print(f"\nCalculating runoff using SCS Curve Number: Q = (P - Ia)² / (P - Ia + S)")
    calc_start = time.time()
    
    # Vectorized SCS calculation
    df['runoff_scs'] = df.apply(
        lambda row: scs_runoff(row['precipitation_mm'], row['curve_number']), 
        axis=1
    )
    
    # Apply Clark routing (compute-heavy)
    df['routed_runoff'] = df.apply(
        lambda row: clark_routing(row['runoff_scs'], row['time_concentration']), 
        axis=1
    )
    
    # Separate baseflow from total runoff (compute-heavy)
    baseflow_results = df.apply(
        lambda row: baseflow_separation(row['routed_runoff'], row['antecedent_moisture']), 
        axis=1,
        result_type='expand'
    )
    df['direct_runoff'] = baseflow_results[0]
    df['baseflow'] = baseflow_results[1]
    df['recession_index'] = baseflow_results[2]
    
    # Calculate peak discharge (compute-heavy)
    df['peak_discharge'] = df.apply(
        lambda row: calculate_peak_discharge(
            row['direct_runoff'], 
            row['contributing_area'], 
            row['time_concentration']
        ), 
        axis=1
    )
    
    calc_time = time.time() - calc_start
    
    # Display results
    print(f"\nResults:")
    print(f"Total records processed: {len(df):,}")
    print(f"Mean precipitation: {df['precipitation_mm'].mean():.2f} mm")
    print(f"Mean SCS runoff: {df['runoff_scs'].mean():.2f} mm")
    print(f"Mean routed runoff: {df['routed_runoff'].mean():.2f} mm")
    print(f"Mean direct runoff: {df['direct_runoff'].mean():.2f} mm")
    print(f"Mean baseflow: {df['baseflow'].mean():.2f} mm")
    print(f"Mean peak discharge: {df['peak_discharge'].mean():.4f} m³/s")
    print(f"Max peak discharge: {df['peak_discharge'].max():.4f} m³/s")
    print(f"\nComputation time: {calc_time:.4f} seconds")
    print(f"Average time per record: {(calc_time / len(df)) * 1000:.4f} ms")
    
    # Save results
    output_file = 'hydrology_results_50k.csv'
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")
    
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Total time: {total_time:.4f} seconds")
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()