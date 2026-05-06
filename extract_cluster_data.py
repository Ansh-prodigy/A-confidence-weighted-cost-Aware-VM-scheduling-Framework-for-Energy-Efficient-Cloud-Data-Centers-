"""
Google Cluster Dataset Extractor
=================================
Extracts clean CPU usage time-series data from the Google Borg Traces
dataset and prepares it for ML training (Random Forest workload predictor).

Input:  borg_traces_data.csv (~400k rows, Google Cluster traces)
Output: google_cluster_cpu_dataset.csv (sliding-window ML training data)

Steps:
  1. Load dataset, parse CPU usage from the 'average_usage' column
  2. Analyze all tasks and select those with meaningful CPU variation
  3. Sort each task by timestamp, extract continuous CPU time-series
  4. Convert CPU usage fraction directly to percentage (0-100)
  5. Create sliding-window samples (removes low-variation windows)
  6. Save cleaned dataset to a new CSV file

Notes:
  - Google Borg reports CPU as a fraction of machine capacity (0.0-1.0)
  - Raw values are typically 0-10% because tasks use small slices
  - We convert this directly to a percentage (cpu = raw * 100)

Author : Research Prototype
Date   : 2026-04-13
"""

import ast
import pandas as pd
import numpy as np

# ================================================================
# Configuration
# ================================================================
INPUT_FILE       = "borg_traces_data.csv/borg_traces_data.csv"
OUTPUT_FILE      = "google_cluster_cpu_dataset.csv"
NUM_TASKS        = 5000       # increased to allow strict task-level filtering
MAX_POINTS       = 1000       # max data points per task
WINDOW_SIZE      = 4          # sliding window size (input features)
MIN_TASK_ROWS    = 20         # minimum rows per task
MIN_CPU_STD      = 0.001      # PART 1: Remove tasks with full std < 0.1% (0.001 fraction)
MIN_CPU_MEAN     = 0.0        # keep all tasks regardless of mean usage (window filter handles it)


# ================================================================
# Step 1: Load dataset and parse CPU usage
# ================================================================
def load_and_parse(filepath: str) -> pd.DataFrame:
    """
    Load the Borg Traces CSV and extract CPU usage from the
    'average_usage' column.

    The 'average_usage' column contains string-encoded dicts like:
      {'cpus': 0.047607421875, 'memory': 0.034423828125}
    We parse this to extract the 'cpus' value (raw fraction).

    Returns:
        DataFrame with columns: [collection_id, start_time, cpu_raw]
    """
    print("=" * 60)
    print("  STEP 1: Loading Google Cluster dataset")
    print("=" * 60)

    # Only load the columns we need (saves memory on 328MB file)
    df = pd.read_csv(
        filepath,
        usecols=["collection_id", "start_time", "average_usage"]
    )
    print(f"  Loaded {len(df):,} rows")
    print(f"  Unique tasks (collection_id): {df['collection_id'].nunique():,}")

    # Parse the 'average_usage' dict string to extract CPU fraction
    def extract_cpu(usage_str):
        """Parse the dict string and return the 'cpus' value."""
        try:
            d = ast.literal_eval(str(usage_str))
            return d.get("cpus", None)
        except (ValueError, SyntaxError):
            return None

    print("  Parsing CPU usage values ...")
    df["cpu_raw"] = df["average_usage"].apply(extract_cpu)

    # Drop rows where CPU usage couldn't be parsed or is NaN
    before = len(df)
    df = df.dropna(subset=["cpu_raw"])
    dropped = before - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped:,} rows with missing CPU usage")

    # Keep only the columns we need
    df = df[["collection_id", "start_time", "cpu_raw"]].copy()

    print(f"  Clean rows: {len(df):,}")
    print(f"  Raw CPU range: [{df['cpu_raw'].min():.6f}, "
          f"{df['cpu_raw'].max():.6f}]")
    print(f"  (Borg reports CPU as fraction of machine capacity)")
    print()

    return df


# ================================================================
# Step 2: Select tasks with meaningful, variable CPU usage
# ================================================================
def select_tasks(df: pd.DataFrame,
                 num_tasks: int = NUM_TASKS) -> list:
    """
    Select tasks with the most interesting (variable) CPU patterns.

    Selection criteria:
      1. At least MIN_TASK_ROWS data points
      2. CPU std dev > MIN_CPU_STD (not a flat line)
      3. CPU mean > MIN_CPU_MEAN (not near-zero idle tasks)

    Sorts by std dev descending to get the most variable tasks first.

    Returns:
        List of collection_id values for the selected tasks.
    """
    print("=" * 60)
    print("  STEP 2: Selecting tasks with variable CPU patterns")
    print("=" * 60)

    # Compute per-task statistics
    stats = df.groupby("collection_id")["cpu_raw"].agg(
        ["count", "mean", "std"]).reset_index()

    print(f"  Total tasks: {len(stats):,}")

    # Apply filters
    initial_count = len(stats)
    stats = stats[stats["count"] >= MIN_TASK_ROWS]
    count_after_rows = len(stats)
    
    stats = stats[stats["std"] >= MIN_CPU_STD]
    count_after_std = len(stats)

    stats = stats[stats["mean"] > MIN_CPU_MEAN]
    count_after_mean = len(stats)

    print(f"  Tasks with enough data (rows >= {MIN_TASK_ROWS}): {count_after_rows}")
    print(f"  Tasks with meaningful variation (std >= {MIN_CPU_STD*100}%): {count_after_std}")
    print(f"  Tasks removed (low variation): {count_after_rows - count_after_std}")
    print(f"  Tasks kept: {count_after_std}")

    # Sort by std descending (most variable = most interesting)
    stats = stats.sort_values("std", ascending=False)

    # Select top N
    selected_stats = stats.head(num_tasks)
    selected_ids = selected_stats["collection_id"].tolist()

    print(f"\n  Selected {len(selected_ids)} tasks for dataset extraction.")
    print()

    return selected_ids


# ================================================================
# Step 3: Extract and normalize time-series per task
# ================================================================
def extract_timeseries(df: pd.DataFrame,
                       task_ids: list,
                       max_points: int = MAX_POINTS) -> dict:
    """
    For each selected task:
      - Sort rows by start_time (chronological order)
      - Extract raw CPU usage
      - Convert CPU fraction directly to percentage (0-100% range)
      - Keep only the first max_points values

    Normalization:
      cpu_pct = cpu_raw * 100.0
      (No min-max scaling, to preserve true magnitude)

    Returns:
        dict: {task_id: [cpu_pct_1, cpu_pct_2, ...], ...}
    """
    print("=" * 60)
    print("  STEP 3: Extracting & normalizing CPU time-series")
    print("=" * 60)

    timeseries = {}

    for i, task_id in enumerate(task_ids):
        # Filter rows for this task
        task_df = df[df["collection_id"] == task_id].copy()

        # Sort by timestamp (chronological order)
        task_df = task_df.sort_values("start_time")

        # Get raw CPU values
        cpu_raw = task_df["cpu_raw"].values

        # Limit to max_points
        if len(cpu_raw) > max_points:
            cpu_raw = cpu_raw[:max_points]

        # Convert fraction directly to percentage
        cpu_normalized = cpu_raw * 100.0
        cpu_normalized = np.round(cpu_normalized, 2)
        timeseries[task_id] = cpu_normalized.tolist()

        # Print summary
        print(f"  Task {i+1} (id={int(task_id)}):")
        print(f"    Points: {len(cpu_normalized)}, "
              f"mean={np.mean(cpu_normalized):.1f}%, "
              f"min={np.min(cpu_normalized):.1f}%, "
              f"max={np.max(cpu_normalized):.1f}%, "
              f"std={np.std(cpu_normalized):.1f}%")

    print()
    return timeseries


# ================================================================
# Step 4: Create sliding-window ML dataset
# ================================================================
def create_sliding_window_dataset(timeseries: dict,
                                   window: int = WINDOW_SIZE):
    """
    Create supervised learning samples from all task time-series
    using a sliding window approach with strict diversity balancing.

    PART 1: Task-level filtering (already handled in select_tasks)
    PART 2: Window-level filtering & Balancing:
      1. Zero-Mean filter: Remove windows where mean(window) == 0 (dead tasks)
      2. Categorize by variation (std):
         - Low: std < 0.05
         - Moderate: 0.05 <= std <= 0.5
         - High: std > 0.5
      3. Balance dataset to target ~30% Low, 40% Moderate, 30% High.
    """
    print("=" * 60)
    print("  STEP 4: Creating sliding-window ML dataset (Strict Diversity)")
    print("=" * 60)

    samples_low = []
    samples_moderate = []
    samples_high = []
    
    total_before = 0
    removed_zero_mean = 0

    for task_id, series in timeseries.items():
        for i in range(len(series) - window):
            total_before += 1
            window_slice = series[i : i + window]
            std_val = np.std(window_slice)
            mean_val = np.mean(window_slice)
            output_val = series[i + window]
            
            # 1. Remove DEAD windows (mean == 0)
            if mean_val == 0:
                removed_zero_mean += 1
                continue
            
            sample = (window_slice, output_val)
            
            # 2. Categorize
            if std_val < 0.05:
                samples_low.append(sample)
            elif std_val > 0.5:
                samples_high.append(sample)
            else:
                samples_moderate.append(sample)

    # 3. Balancing Logic to hit 30% Low, 40% Moderate, 30% High
    # We use the available 'High' or 'Moderate' samples as the bottleneck.
    count_high = len(samples_high)
    count_moderate = len(samples_moderate)
    count_low_pool = len(samples_low)

    # Calculate target total based on high/moderate counts
    # If high is 30% of total, then total = high / 0.3
    # If moderate is 40% of total, then total = moderate / 0.4
    # We'll take the maximum possible total that we can support.
    
    # Target Low count based on what we have in other categories
    # total = count_high / 0.3
    # target_low = total * 0.3 = count_high (ideally)
    # target_moderate = total * 0.4 = count_high * 4/3
    
    # Let's simplify: Keep all High, then keep enough Moderate and Low to match ratios
    # Moderate = High * 4/3
    # Low = High
    target_moderate = int(count_high * (4/3))
    target_low = int(count_high)
    
    # Ensure we don't exceed available samples
    keep_moderate = min(count_moderate, target_moderate)
    keep_low = min(count_low_pool, target_low)
    
    # Also ensure we have at least 1000 samples if possible
    # If High is too small, we might need to relax ratios to reach 1000
    current_total = count_high + keep_moderate + keep_low
    if current_total < 1000 and (count_low_pool + count_moderate + count_high) >= 1000:
        # Relax balancing to reach 1000 samples
        remaining = 1000 - current_total
        # Add from moderate pool first
        add_mod = min(count_moderate - keep_moderate, remaining // 2)
        keep_moderate += add_mod
        remaining -= add_mod
        # Then add from low pool
        add_low = min(count_low_pool - keep_low, remaining)
        keep_low += add_low

    np.random.seed(42)
    
    # Subsample Low
    if len(samples_low) > keep_low:
        indices = np.random.choice(len(samples_low), keep_low, replace=False)
        final_low = [samples_low[i] for i in indices]
        removed_flatness = len(samples_low) - keep_low
    else:
        final_low = samples_low
        removed_flatness = 0
        
    # Subsample Moderate
    if len(samples_moderate) > keep_moderate:
        indices = np.random.choice(len(samples_moderate), keep_moderate, replace=False)
        final_moderate = [samples_moderate[i] for i in indices]
    else:
        final_moderate = samples_moderate
        
    all_samples = final_low + final_moderate + samples_high
    np.random.shuffle(all_samples)
    
    X = np.array([s[0] for s in all_samples])
    y = np.array([s[1] for s in all_samples])
    total_samples = len(X)

    if total_samples > 0:
        pct_low = (len(final_low) / total_samples) * 100
        pct_moderate = (len(final_moderate) / total_samples) * 100
        pct_high = (len(samples_high) / total_samples) * 100
    else:
        pct_low = pct_moderate = pct_high = 0

    print(f"  Total samples before filtering : {total_before:,}")
    print(f"  Samples removed due to flatness: {removed_flatness:,}")
    print(f"  Samples removed due to zero CPU: {removed_zero_mean:,}")
    print(f"  Final dataset size             : {total_samples:,}")
    
    print(f"\n  Distribution of final dataset:")
    print(f"    - % low variation (std < 0.05) : {pct_low:5.1f}%")
    print(f"    - % moderate variation         : {pct_moderate:5.1f}%")
    print(f"    - % high variation (std > 0.5)  : {pct_high:5.1f}%")
    print()

    # Show 10 random sample windows (as requested)
    print("  Sample input/output pairs (10 random samples):")
    if total_samples >= 10:
        indices = np.random.choice(total_samples, 10, replace=False)
    else:
        indices = range(total_samples)
        
    for idx in indices:
        inp = X[idx]
        out = y[idx]
        print(f"    Input: [{inp[0]:6.2f}, {inp[1]:6.2f}, "
              f"{inp[2]:6.2f}, {inp[3]:6.2f}]  "
              f"->  Output: {out:6.2f}%")
    print()

    return X, y


# ================================================================
# Step 5: Save to CSV
# ================================================================
def save_dataset(X, y, filepath: str = OUTPUT_FILE):
    """
    Save the sliding-window dataset to CSV.

    Columns: cpu_t4, cpu_t3, cpu_t2, cpu_t1, cpu_next
    (t4 = oldest, t1 = most recent, cpu_next = prediction target)
    """
    print("=" * 60)
    print("  STEP 5: Saving dataset to CSV")
    print("=" * 60)

    # Create DataFrame with labeled columns
    columns = [f"cpu_t{WINDOW_SIZE - i}" for i in range(WINDOW_SIZE)]
    columns.append("cpu_next")

    data = np.column_stack([X, y])
    df = pd.DataFrame(data, columns=columns)

    df.to_csv(filepath, index=False)
    print(f"  Saved to: {filepath}")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {columns}")
    print()

    # Preview
    print("  Preview (first 5 rows):")
    print(df.head().to_string(index=False))
    print()

    return df


# ================================================================
# Main
# ================================================================
def main():
    print()
    print("=" * 60)
    print("  GOOGLE CLUSTER DATASET EXTRACTOR")
    print("  Preparing CPU time-series for ML training")
    print("=" * 60)
    print()

    # Step 1: Load and parse
    df = load_and_parse(INPUT_FILE)

    # Step 2: Select variable tasks
    task_ids = select_tasks(df, num_tasks=NUM_TASKS)

    # Step 3: Extract & normalize time-series
    timeseries = extract_timeseries(df, task_ids, max_points=MAX_POINTS)

    # Step 4: Create ML dataset
    X, y = create_sliding_window_dataset(timeseries)

    # Step 5: Save
    save_dataset(X, y)

    # Final summary
    print("=" * 60)
    print("  DONE")
    print("=" * 60)
    print(f"  Tasks selected       : {len(task_ids)}")
    print(f"  Total ML samples     : {len(X):,}")
    print(f"  Output file          : {OUTPUT_FILE}")
    print(f"  Window size          : {WINDOW_SIZE}")
    print(f"  Value range          : Direct percentage (0-100%)")
    print(f"  Ready for training with Random Forest!")
    print("=" * 60)
    print()


if __name__ == "__main__":
    main()
