"""
Hydrology MPI Example - Parallel SCS runoff workflow
Reads hydrology_data_50k.csv and performs MPI-enabled hydrologic processing across partitions.
"""

from mpi4py import MPI
import pandas as pd
import numpy as np
import time


def scs_runoff(P, CN):
    """
    Calculate surface runoff using the SCS Curve Number method.

    Equation: Q = (P - Ia)^2 / (P - Ia + S), where Ia = 0.2 * S
    """
    S = (25400.0 / CN) - 254.0
    Ia = 0.2 * S
    if P <= Ia:
        return 0.0
    return (P - Ia) ** 2 / (P - Ia + S)


def clark_routing(runoff, time_concentration, duration_step=1):
    """
    Apply Clark's time-area method for runoff routing.
    """
    routed = runoff
    num_reaches = max(2, int(time_concentration / duration_step))
    for _ in range(num_reaches):
        storage_coeff = time_concentration / num_reaches
        routed = routed * (1 - np.exp(-duration_step / storage_coeff))
    return routed


def baseflow_separation(total_runoff, antecedent_moisture=0.5):
    """
    Separate baseflow from total runoff using exponential recession.
    """
    recession_constant = 0.95 - (antecedent_moisture * 0.3)
    direct_runoff = total_runoff * (1 - antecedent_moisture)
    baseflow = total_runoff * antecedent_moisture
    recession_index = 0.0
    for day in range(1, 31):
        recession_index += baseflow * (recession_constant ** day)
    return direct_runoff, baseflow, recession_index


def calculate_peak_discharge(runoff, contributing_area_sqkm, time_concentration):
    """
    Calculate peak discharge using a rational-style intensity approximation.
    """
    intensity = 100.0 / (time_concentration + 10.0) ** 0.7
    area_m2 = contributing_area_sqkm * 1e6
    runoff_m3 = (runoff / 1000.0) * area_m2
    peak_factor = 0.0
    for t in np.linspace(0.0, time_concentration, 50):
        peak_factor += np.sin(np.pi * t / time_concentration) * intensity / 50.0
    return (runoff_m3 * peak_factor) / (time_concentration * 60.0)


def compute_partition_metrics(df):
    """Compute the full hydrology workflow on a dataframe partition."""
    df['runoff_scs'] = df.apply(
        lambda row: scs_runoff(row['precipitation_mm'], row['curve_number']),
        axis=1
    )
    df['routed_runoff'] = df.apply(
        lambda row: clark_routing(row['runoff_scs'], row['time_concentration']),
        axis=1
    )
    baseflow_results = df.apply(
        lambda row: baseflow_separation(row['routed_runoff'], row['antecedent_moisture']),
        axis=1,
        result_type='expand'
    )
    df['direct_runoff'] = baseflow_results[0]
    df['baseflow'] = baseflow_results[1]
    df['recession_index'] = baseflow_results[2]
    df['peak_discharge'] = df.apply(
        lambda row: calculate_peak_discharge(
            row['direct_runoff'],
            row['contributing_area'],
            row['time_concentration']
        ),
        axis=1
    )
    return df


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        print("=" * 60)
        print("Hydrology MPI Example - Parallel SCS Runoff Workflow")
        print(f"Running on {size} processes")
        print("=" * 60)

        input_file = 'hydrology_data_50k.csv'
        print(f"\nReading data from {input_file}...")

        start_time = time.time()
        df = pd.read_csv(input_file)
        read_time = time.time() - start_time

        print(f"Loaded {len(df):,} data points in {read_time:.4f} seconds")
        print(f"\nData preview:")
        print(df.head())
    else:
        df = None

    df = comm.bcast(df, root=0)

    rows_per_process = len(df) // size
    remainder = len(df) % size
    start_idx = rank * rows_per_process + min(rank, remainder)
    end_idx = start_idx + rows_per_process + (1 if rank < remainder else 0)

    local_df = df.iloc[start_idx:end_idx].copy()

    if rank == 0:
        print(f"\nDistributing {len(df):,} rows across {size} ranks")
        calc_start = time.time()

    local_df = compute_partition_metrics(local_df)

    all_results = comm.gather(local_df, root=0)

    if rank == 0:
        calc_time = time.time() - calc_start
        df = pd.concat(all_results, ignore_index=True)

        print(f"\nResults:")
        print(f"Total records processed: {len(df):,}")
        print(f"Mean SCS runoff: {df['runoff_scs'].mean():.2f} mm")
        print(f"Mean routed runoff: {df['routed_runoff'].mean():.2f} mm")
        print(f"Mean direct runoff: {df['direct_runoff'].mean():.2f} mm")
        print(f"Mean baseflow: {df['baseflow'].mean():.2f} mm")
        print(f"Mean peak discharge: {df['peak_discharge'].mean():.4f} m³/s")
        print(f"Max peak discharge: {df['peak_discharge'].max():.4f} m³/s")
        print(f"\nComputation time: {calc_time:.4f} seconds")

        output_file = 'hydrology_results_50k_mpi.csv'
        df.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")

        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print(f"Total time: {total_time:.4f} seconds")
        print(f"Dataset size: {len(df):,} points")
        print(f"MPI ranks used: {size}")
        print("MPI Example completed!")
        print("=" * 60)


if __name__ == "__main__":
    main()