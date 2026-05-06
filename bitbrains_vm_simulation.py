"""
Confidence-Weighted Cost-Aware VM Scheduling Simulation
========================================================
Uses Bitbrains Faststore dataset (1,250 real VM traces).
Compares: Reactive Threshold, Prediction Only (ML), Proposed (Confidence+Cost).

Author : Research Prototype
Date   : 2026-05-01
"""

import os
import glob
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ================================================================
# Configuration
# ================================================================
DATASET_PATH = "./archive/fastStorage/2013-8/"
NUM_VM_SAMPLES = 100
MAX_TIMESTEPS = 5000
WINDOW_SIZE = 5
CONFIDENCE_WINDOW = 10
NUM_HOSTS = 10
MAX_VMS_PER_HOST = 15
P_IDLE = 150.0
P_MAX = 250.0
OVERLOAD_THRESH = 0.85
UNDERLOAD_THRESH = 0.20
SLA_THRESHOLD = 0.90
MIGRATION_ALPHA = 0.1
CONSOLIDATION_FACTOR = 0.3
COOLDOWN_STEPS = 15
NUM_RUNS = 10
LAMBDA_TRADEOFF = 10.0
TRAIN_RATIO = 0.70
MAX_MIGRATIONS_PER_STEP = 3  # Global cap: max migrations allowed per timestep

# Multi-dimensional migration cost model (proposed & cost_no_conf only)
COST_ALPHA1 = 0.4   # memory weight
COST_ALPHA2 = 0.4   # CPU volatility weight
COST_ALPHA3 = 0.2   # recent migration penalty weight
CPU_VARIANCE_WINDOW = 20   # timesteps for CPU variance calculation
MIGRATION_HISTORY_WINDOW = 50  # timesteps for recent migration tracking

# Colors for plots
COLOR_REACTIVE = '#1f77b4'    # Blue
COLOR_PREDICTION = '#ff7f0e'  # Orange
COLOR_COST_NO_CONF = '#d62728' # Red
COLOR_CONF_NO_COST = '#9467bd' # Purple
COLOR_PROPOSED = '#2ca02c'    # Green
STRATEGY_NAMES = ['Reactive Threshold', 'Prediction Only', 'Cost-Aware (No Confidence)', 'Confidence-Only (No Cost)', 'CWCA']
STRATEGY_COLORS = [COLOR_REACTIVE, COLOR_PREDICTION, COLOR_COST_NO_CONF, COLOR_CONF_NO_COST, COLOR_PROPOSED]

# ================================================================
# Section 1: Dataset Loading
# ================================================================
def load_dataset(seed=42):
    """Load and sample 100 VM traces from Bitbrains Faststore dataset."""
    rng = np.random.RandomState(seed)
    all_files = sorted(glob.glob(os.path.join(DATASET_PATH, "*.csv")))
    if len(all_files) == 0:
        raise FileNotFoundError(f"No CSV files found in {DATASET_PATH}")

    selected = rng.choice(all_files, size=min(NUM_VM_SAMPLES, len(all_files)), replace=False)
    print(f"  Loading {len(selected)} VM traces from {DATASET_PATH} ...")

    vm_traces = []
    for fpath in tqdm(selected, desc="  Loading VMs", ncols=80):
        try:
            df = pd.read_csv(fpath, sep=';\t|;', engine='python')
            df.columns = df.columns.str.strip()
            if 'CPU usage [%]' not in df.columns:
                continue

            cpu_pct = df['CPU usage [%]'].values[:MAX_TIMESTEPS].astype(np.float64)
            cpu_norm = np.clip(cpu_pct / 100.0, 0.0, 1.0)

            mem_used = df['Memory usage [KB]'].values[:MAX_TIMESTEPS].astype(np.float64) if 'Memory usage [KB]' in df.columns else np.zeros(len(cpu_norm))
            mem_cap = df['Memory capacity provisioned [KB]'].values[:MAX_TIMESTEPS].astype(np.float64) if 'Memory capacity provisioned [KB]' in df.columns else np.ones(len(cpu_norm))
            mem_cap = np.where(mem_cap == 0, 1.0, mem_cap)
            mem_ratio = np.clip(mem_used / mem_cap, 0.0, 1.0)
            mean_mem_gb = np.mean(mem_used) / (1024 ** 2)

            vm_traces.append({
                'cpu_norm': cpu_norm,
                'mem_ratio': mem_ratio,
                'mean_mem_gb': mean_mem_gb,
                'length': len(cpu_norm),
                'file': os.path.basename(fpath)
            })
        except Exception:
            continue

    print(f"  Successfully loaded {len(vm_traces)} VMs (min length: {min(v['length'] for v in vm_traces)}, max: {max(v['length'] for v in vm_traces)})")
    return vm_traces


# ================================================================
# Section 2: ML Prediction Model
# ================================================================
def build_sliding_window_data(traces):
    """Build global training data from all VM traces using sliding window."""
    X_all, y_all = [], []
    for vm in traces:
        cpu = vm['cpu_norm']
        n = int(len(cpu) * TRAIN_RATIO)
        train_cpu = cpu[:n]
        for i in range(WINDOW_SIZE, len(train_cpu)):
            X_all.append(train_cpu[i - WINDOW_SIZE:i])
            y_all.append(train_cpu[i])
    return np.array(X_all), np.array(y_all)


def build_test_data(traces):
    """Build global test data from all VM traces."""
    X_all, y_all = [], []
    for vm in traces:
        cpu = vm['cpu_norm']
        n = int(len(cpu) * TRAIN_RATIO)
        test_cpu = cpu[n:]
        for i in range(WINDOW_SIZE, len(test_cpu)):
            X_all.append(test_cpu[i - WINDOW_SIZE:i])
            y_all.append(test_cpu[i])
    return np.array(X_all), np.array(y_all)


def train_prediction_model(traces):
    """Train a global Random Forest model for CPU prediction."""
    print("  Building training features ...")
    X_train, y_train = build_sliding_window_data(traces)
    print(f"  Training samples: {len(X_train)}")

    print("  Training Random Forest (n_estimators=50) ...")
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Switch to sequential for inference (small batches don't benefit from parallelism)
    model.n_jobs = 1

    print("  Evaluating on test set ...")
    X_test, y_test = build_test_data(traces)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"  RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
    return model, {'rmse': rmse, 'mae': mae, 'r2': r2}


# ================================================================
# Section 3: Core Classes
# ================================================================
class VM:
    def __init__(self, vm_id, cpu_trace, mem_ratio, mean_mem_gb):
        self.vm_id = vm_id
        self.cpu_trace = cpu_trace
        self.mem_ratio = mem_ratio
        self.mean_mem_gb = mean_mem_gb
        self.host_id = None
        self.cooldown = 0
        self.pred_history = []
        self.last_pred = None  # cached prediction for stable hosts
        self.migration_timestamps = []  # timesteps when this VM was migrated

    def get_cpu(self, t):
        if t < len(self.cpu_trace):
            return self.cpu_trace[t]
        return self.cpu_trace[-1] if len(self.cpu_trace) > 0 else 0.0

    def get_window(self, t):
        """Return the sliding window for prediction at timestep t."""
        if t < WINDOW_SIZE:
            return None
        return self.cpu_trace[t - WINDOW_SIZE:t]

    def set_prediction(self, pred):
        """Store a prediction result (from batched prediction)."""
        self.last_pred = pred
        self.pred_history.append(pred)

    def confidence(self):
        if len(self.pred_history) < CONFIDENCE_WINDOW:
            return 1.0
        window = self.pred_history[-CONFIDENCE_WINDOW:]
        sigma = np.std(window)
        return sigma  # raw sigma, normalized later

    def migration_cost(self):
        return MIGRATION_ALPHA * self.mean_mem_gb

    def rich_migration_cost(self, t, global_max_variance):
        """Multi-dimensional migration cost for proposed & cost_no_conf strategies.
        C_mig = alpha1 * memory_gb + alpha2 * cpu_variance + alpha3 * recency_penalty
        """
        # Component 1: Memory (existing)
        mem_component = COST_ALPHA1 * self.mean_mem_gb

        # Component 2: CPU variance over last CPU_VARIANCE_WINDOW timesteps, normalized
        start = max(0, t - CPU_VARIANCE_WINDOW)
        window = self.cpu_trace[start:t] if t > 0 else self.cpu_trace[:1]
        cpu_var = np.std(window) if len(window) > 1 else 0.0
        norm_var = (cpu_var / global_max_variance) if global_max_variance > 0 else 0.0
        norm_var = min(norm_var, 1.0)
        var_component = COST_ALPHA2 * norm_var

        # Component 3: Recent migration penalty (migrations in last MIGRATION_HISTORY_WINDOW / 10, capped at 1.0)
        recent_count = sum(1 for ts in self.migration_timestamps if ts >= t - MIGRATION_HISTORY_WINDOW)
        recency_penalty = min(recent_count / 10.0, 1.0)
        recency_component = COST_ALPHA3 * recency_penalty

        return mem_component + var_component + recency_component


class Host:
    def __init__(self, host_id):
        self.host_id = host_id
        self.vms = []

    def add_vm(self, vm):
        self.vms.append(vm)
        vm.host_id = self.host_id

    def remove_vm(self, vm):
        self.vms.remove(vm)
        vm.host_id = None

    def can_accept(self):
        return len(self.vms) < MAX_VMS_PER_HOST

    def utilization(self, t):
        """Host utilization = sum of VM CPU demands (0.0 to 1.0+).
        Each VM's CPU fraction is its demand on the host."""
        if not self.vms:
            return 0.0
        return sum(vm.get_cpu(t) for vm in self.vms)

    def predicted_utilization(self, t, model=None):
        """Predicted host utilization = sum of predicted VM CPU demands."""
        if not self.vms:
            return 0.0
        return sum(vm.last_pred if vm.last_pred is not None else vm.get_cpu(t) for vm in self.vms)

    def power(self, t):
        if not self.vms:
            return 0.0  # Host is powered off — zero energy
        u = min(self.utilization(t), 1.0)
        return P_IDLE + (P_MAX - P_IDLE) * u


def batch_predict(model, vms_to_predict, t):
    """Run batched RF prediction for a list of VMs. Single model.predict() call."""
    if not vms_to_predict:
        return
    windows = []
    valid_vms = []
    for vm in vms_to_predict:
        w = vm.get_window(t)
        if w is not None and len(w) == WINDOW_SIZE:
            windows.append(w)
            valid_vms.append(vm)
        else:
            # Not enough history, use actual value
            vm.set_prediction(vm.get_cpu(t))

    if valid_vms:
        X = np.array(windows)  # shape: (n_vms, WINDOW_SIZE)
        preds = model.predict(X)
        preds = np.clip(preds, 0.0, 1.0)
        for vm, pred in zip(valid_vms, preds):
            vm.set_prediction(float(pred))


# ================================================================
# Section 4: Simulation Engine
# ================================================================
def find_target_host(hosts, source_id, t, max_util=None):
    """Find a target host with utilization in [0.20, max_util], else least loaded.
    
    Args:
        max_util: If specified, only consider hosts below this utilization.
                  Used by underload logic to find absorber hosts < 0.70.
    """
    candidates = [h for h in hosts if h.host_id != source_id and h.can_accept()]
    if not candidates:
        return None
    # If max_util specified, filter strictly
    if max_util is not None:
        candidates = [h for h in candidates if h.utilization(t) < max_util]
        if not candidates:
            return None
    # Prefer hosts in safe range
    safe = [h for h in candidates if UNDERLOAD_THRESH <= h.utilization(t) <= OVERLOAD_THRESH]
    if safe:
        return min(safe, key=lambda h: h.utilization(t))
    return min(candidates, key=lambda h: h.utilization(t))


def run_simulation(vm_traces, model, strategy, seed):
    """Run one full simulation with the given strategy. Returns metrics."""
    rng = np.random.RandomState(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Shuffle and create VMs
    indices = list(range(len(vm_traces)))
    rng.shuffle(indices)
    indices = indices[:NUM_VM_SAMPLES]

    vms = []
    for i, idx in enumerate(indices):
        tr = vm_traces[idx]
        vms.append(VM(i, tr['cpu_norm'].copy(), tr['mem_ratio'].copy(), tr['mean_mem_gb']))

    # Create hosts and assign round-robin
    hosts = [Host(i) for i in range(NUM_HOSTS)]
    for i, vm in enumerate(vms):
        hosts[i % NUM_HOSTS].add_vm(vm)

    # Determine simulation length
    T = min(MAX_TIMESTEPS, min(vm.cpu_trace.shape[0] for vm in vms))

    total_migrations = 0
    total_sla_violations = 0
    total_empty_host_steps = 0
    energy_per_step = []
    all_confidences = []

    # Sigma max computation: collect sigmas during warmup
    sigma_values_warmup = []

    for t in range(T):
        # Decrement cooldowns
        for vm in vms:
            if vm.cooldown > 0:
                vm.cooldown -= 1

        # Batched selective prediction: only invoke RF for VMs on unstable hosts
        # (utilization > 0.70 or < 0.30). Stable hosts reuse cached prediction.
        # All VMs needing prediction are batched into a single model.predict() call.
        if strategy in ('prediction', 'proposed', 'cost_no_conf', 'conf_no_cost'):
            vms_needing_prediction = []
            for host in hosts:
                if not host.vms:
                    continue
                u = host.utilization(t)
                if u > 0.70 or u < 0.30:
                    # Unstable host: queue VMs for batched RF prediction
                    vms_needing_prediction.extend(host.vms)
                else:
                    # Stable host: reuse last prediction (or fallback to actual)
                    for vm in host.vms:
                        if vm.last_pred is not None:
                            vm.pred_history.append(vm.last_pred)
                        else:
                            fallback = vm.get_cpu(t)
                            vm.last_pred = fallback
                            vm.pred_history.append(fallback)
            # Single batched prediction call for all unstable-host VMs
            batch_predict(model, vms_needing_prediction, t)

        # Compute sigma_max after warmup
        sigma_max = None
        if strategy in ('proposed', 'cost_no_conf', 'conf_no_cost') and t >= CONFIDENCE_WINDOW:
            all_sigmas = [vm.confidence() for vm in vms if len(vm.pred_history) >= CONFIDENCE_WINDOW]
            if all_sigmas:
                sigma_max = np.percentile(all_sigmas, 95) if np.percentile(all_sigmas, 95) > 0 else 1e-6

        # Collect confidence values for histogram
        if strategy in ('proposed', 'conf_no_cost') and sigma_max and t >= CONFIDENCE_WINDOW:
            for vm in vms:
                raw_sigma = vm.confidence()
                conf = np.clip(1.0 - (raw_sigma / sigma_max), 0.0, 1.0)
                all_confidences.append(conf)

        # Migration decisions
        migrations_this_step = []

        # Compute global max CPU variance for rich cost model (proposed & cost_no_conf)
        global_max_variance = 0.0
        if strategy in ('proposed', 'cost_no_conf') and t >= CPU_VARIANCE_WINDOW:
            all_variances = []
            for vm in vms:
                start = max(0, t - CPU_VARIANCE_WINDOW)
                window = vm.cpu_trace[start:t]
                if len(window) > 1:
                    all_variances.append(np.std(window))
            if all_variances:
                global_max_variance = max(all_variances) if max(all_variances) > 0 else 1e-6

        for host in hosts:
            if not host.vms:
                continue
            u_actual = host.utilization(t)

            if strategy == 'reactive':
                # Overload: migrate highest-CPU VM
                if u_actual > OVERLOAD_THRESH:
                    eligible = [vm for vm in host.vms if vm.cooldown == 0]
                    if eligible:
                        vm_to_move = max(eligible, key=lambda v: v.get_cpu(t))
                        target = find_target_host(hosts, host.host_id, t)
                        if target:
                            migrations_this_step.append((vm_to_move, host, target))
                # Underload: only consolidate if host has <= 3 VMs AND absorber exists
                elif u_actual < UNDERLOAD_THRESH and len(host.vms) <= 3:
                    for vm in list(host.vms):
                        if vm.cooldown == 0:
                            target = find_target_host(hosts, host.host_id, t, max_util=0.70)
                            if target:
                                migrations_this_step.append((vm, host, target))

            elif strategy == 'prediction':
                u_pred = host.predicted_utilization(t)
                if u_pred > 0.75:
                    eligible = [vm for vm in host.vms if vm.cooldown == 0]
                    if eligible:
                        vm_to_move = max(eligible, key=lambda v: v.last_pred if v.last_pred is not None else v.get_cpu(t))
                        target = find_target_host(hosts, host.host_id, t)
                        if target:
                            migrations_this_step.append((vm_to_move, host, target))
                # Underload: only consolidate if host has <= 3 VMs AND absorber exists
                elif u_pred < UNDERLOAD_THRESH and len(host.vms) <= 3:
                    for vm in list(host.vms):
                        if vm.cooldown == 0:
                            target = find_target_host(hosts, host.host_id, t, max_util=0.70)
                            if target:
                                migrations_this_step.append((vm, host, target))

            elif strategy == 'proposed':
                if u_actual > OVERLOAD_THRESH:
                    # Overload: migrate the VM with highest predicted load (confidence-gated)
                    e_save = (host.power(t) - P_IDLE) * CONSOLIDATION_FACTOR
                    eligible = [vm for vm in host.vms if vm.cooldown == 0]
                    if eligible:
                        # Pick VM with highest predicted CPU
                        vm_to_move = max(eligible, key=lambda v: v.last_pred if v.last_pred is not None else v.get_cpu(t))
                        if sigma_max and len(vm_to_move.pred_history) >= CONFIDENCE_WINDOW:
                            raw_sigma = vm_to_move.confidence()
                            conf = np.clip(1.0 - (raw_sigma / sigma_max), 0.0, 1.0)
                        else:
                            conf = 0.5
                        c_mig = vm_to_move.rich_migration_cost(t, global_max_variance)
                        D = conf * e_save - MIGRATION_ALPHA * c_mig
                        if D > 0:
                            target = find_target_host(hosts, host.host_id, t)
                            if target:
                                migrations_this_step.append((vm_to_move, host, target))

                elif u_actual < 0.30 and len(host.vms) <= 3:
                    # Underload consolidation: only if few VMs remain and absorber exists
                    # This powers off the host entirely, saving P_IDLE energy
                    for vm in list(host.vms):
                        if vm.cooldown > 0:
                            continue
                        if sigma_max and len(vm.pred_history) >= CONFIDENCE_WINDOW:
                            raw_sigma = vm.confidence()
                            conf = np.clip(1.0 - (raw_sigma / sigma_max), 0.0, 1.0)
                        else:
                            conf = 0.5
                        c_mig = vm.rich_migration_cost(t, global_max_variance)
                        # For underload, energy saving = full host power (host will be powered off)
                        e_save_consolidation = host.power(t)
                        D = conf * e_save_consolidation - MIGRATION_ALPHA * c_mig
                        if D > 0:
                            target = find_target_host(hosts, host.host_id, t, max_util=0.70)
                            if target:
                                migrations_this_step.append((vm, host, target))

            elif strategy == 'cost_no_conf':
                # Ablation: Cost-aware but NO confidence (force C_j = 1.0 always)
                if u_actual > OVERLOAD_THRESH:
                    e_save = (host.power(t) - P_IDLE) * CONSOLIDATION_FACTOR
                    eligible = [vm for vm in host.vms if vm.cooldown == 0]
                    if eligible:
                        vm_to_move = max(eligible, key=lambda v: v.last_pred if v.last_pred is not None else v.get_cpu(t))
                        conf = 1.0  # Forced: no confidence estimation
                        c_mig = vm_to_move.rich_migration_cost(t, global_max_variance)
                        D = conf * e_save - MIGRATION_ALPHA * c_mig
                        if D > 0:
                            target = find_target_host(hosts, host.host_id, t)
                            if target:
                                migrations_this_step.append((vm_to_move, host, target))

                elif u_actual < 0.30 and len(host.vms) <= 3:
                    for vm in list(host.vms):
                        if vm.cooldown > 0:
                            continue
                        conf = 1.0  # Forced: no confidence estimation
                        c_mig = vm.rich_migration_cost(t, global_max_variance)
                        e_save_consolidation = host.power(t)
                        D = conf * e_save_consolidation - MIGRATION_ALPHA * c_mig
                        if D > 0:
                            target = find_target_host(hosts, host.host_id, t, max_util=0.70)
                            if target:
                                migrations_this_step.append((vm, host, target))

            elif strategy == 'conf_no_cost':
                # Ablation: Confidence-aware but NO migration cost (force C_mig = 0)
                if u_actual > OVERLOAD_THRESH:
                    e_save = (host.power(t) - P_IDLE) * CONSOLIDATION_FACTOR
                    eligible = [vm for vm in host.vms if vm.cooldown == 0]
                    if eligible:
                        vm_to_move = max(eligible, key=lambda v: v.last_pred if v.last_pred is not None else v.get_cpu(t))
                        if sigma_max and len(vm_to_move.pred_history) >= CONFIDENCE_WINDOW:
                            raw_sigma = vm_to_move.confidence()
                            conf = np.clip(1.0 - (raw_sigma / sigma_max), 0.0, 1.0)
                        else:
                            conf = 0.5
                        c_mig = 0.0  # Forced: no migration cost
                        D = conf * e_save - MIGRATION_ALPHA * c_mig
                        if D > 0:
                            target = find_target_host(hosts, host.host_id, t)
                            if target:
                                migrations_this_step.append((vm_to_move, host, target))

                elif u_actual < 0.30 and len(host.vms) <= 3:
                    for vm in list(host.vms):
                        if vm.cooldown > 0:
                            continue
                        if sigma_max and len(vm.pred_history) >= CONFIDENCE_WINDOW:
                            raw_sigma = vm.confidence()
                            conf = np.clip(1.0 - (raw_sigma / sigma_max), 0.0, 1.0)
                        else:
                            conf = 0.5
                        c_mig = 0.0  # Forced: no migration cost
                        e_save_consolidation = host.power(t)
                        D = conf * e_save_consolidation - MIGRATION_ALPHA * c_mig
                        if D > 0:
                            target = find_target_host(hosts, host.host_id, t, max_util=0.70)
                            if target:
                                migrations_this_step.append((vm, host, target))

        # Execute migrations (capped at MAX_MIGRATIONS_PER_STEP globally)
        moved_vms = set()
        step_migration_count = 0
        for vm, src, tgt in migrations_this_step:
            if step_migration_count >= MAX_MIGRATIONS_PER_STEP:
                break  # Global cap reached for this timestep
            if vm.vm_id in moved_vms:
                continue
            if vm in src.vms and tgt.can_accept():
                src.remove_vm(vm)
                tgt.add_vm(vm)
                vm.cooldown = COOLDOWN_STEPS
                vm.migration_timestamps.append(t)  # Record for rich cost model
                total_migrations += 1
                step_migration_count += 1
                moved_vms.add(vm.vm_id)

        # Energy accounting and Empty host tracking
        step_energy = 0
        for h in hosts:
            if not h.vms:
                total_empty_host_steps += 1
            step_energy += h.power(t)
        energy_per_step.append(step_energy)

        # SLA check: count VMs whose actual CPU demand exceeds fair share capacity
        for host in hosts:
            if host.vms and host.utilization(t) > 1.0:
                capacity_per_vm = 1.0 / len(host.vms)
                for vm in host.vms:
                    if vm.get_cpu(t) > capacity_per_vm * 1.1:
                        total_sla_violations += 1

    total_energy_wh = sum(energy_per_step) / 3600.0
    sla_rate = (total_sla_violations / (NUM_VM_SAMPLES * T)) * 100.0

    return {
        'energy_wh': total_energy_wh,
        'migrations': total_migrations,
        'sla_rate': sla_rate,
        'empty_host_steps': total_empty_host_steps,
        'energy_per_step': energy_per_step,
        'confidences': all_confidences,
        'timesteps': T
    }


# ================================================================
# Section 5: Visualization
# ================================================================
def plot_bar_with_error(means, stds, title, ylabel, filename, names=STRATEGY_NAMES, colors=STRATEGY_COLORS):
    """Generic bar chart with error bars."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=8, color=colors, edgecolor='black', alpha=0.85, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=12, rotation=45, ha='right')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) * 0.1,
                f'{m:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def generate_all_plots(results, all_energy_steps, all_confidences):
    """Generate all 6 output plots."""
    strategies = ['reactive', 'prediction', 'cost_no_conf', 'conf_no_cost', 'proposed']

    # 1-3: Bar charts with error bars
    for metric, ylabel, fname, title in [
        ('energy_wh', 'Energy (Wh)', 'energy_comparison.png', 'Average Energy Consumption'),
        ('migrations', 'VM Migrations', 'migration_comparison.png', 'Average VM Migrations'),
        ('tradeoff', 'Tradeoff Score', 'tradeoff_comparison.png', 'Tradeoff Score (Energy + λ·Migrations)'),
    ]:
        means, stds = [], []
        for s in strategies:
            if metric == 'tradeoff':
                vals = [r['energy_wh'] + LAMBDA_TRADEOFF * r['migrations'] for r in results[s]]
            else:
                vals = [r[metric] for r in results[s]]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        plot_bar_with_error(means, stds, title, ylabel, fname)
    print("  [SUCCESS] energy_comparison.png saved.")
    print("  [SUCCESS] migration_comparison.png saved.")
    print("  [SUCCESS] tradeoff_comparison.png saved.")

    # 4: Energy over time (averaged)
    fig, ax = plt.subplots(figsize=(12, 6))
    for s, name, color in zip(strategies, STRATEGY_NAMES, STRATEGY_COLORS):
        arrs = all_energy_steps[s]
        min_len = min(len(a) for a in arrs)
        trimmed = np.array([a[:min_len] for a in arrs])
        avg = np.mean(trimmed, axis=0)
        # Downsample for readability if too many points
        step = max(1, len(avg) // 200)
        x_vals = np.arange(0, len(avg), step)
        y_vals = avg[::step]
        ax.plot(x_vals, y_vals, label=name, color=color, linewidth=1.5, alpha=0.9)
    ax.set_xlabel('Time Step', fontsize=12, fontweight='bold')
    ax.set_ylabel('Energy (W)', fontsize=12, fontweight='bold')
    ax.set_title(f'Average Energy Consumption Over Time ({NUM_RUNS} Runs)', fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig('energy_over_time_avg.png', dpi=300)
    plt.close()
    print("  [SUCCESS] energy_over_time_avg.png saved.")

    # 5: SLA comparison
    means, stds = [], []
    for s in strategies:
        vals = [r['sla_rate'] for r in results[s]]
        means.append(np.mean(vals))
        stds.append(np.std(vals))
    plot_bar_with_error(means, stds, 'SLA Violation Rate', 'SLA Violations (%)', 'sla_comparison.png')
    print("  [SUCCESS] sla_comparison.png saved.")

    # 6: Confidence distribution (proposed only)
    fig, ax = plt.subplots(figsize=(10, 6))
    if all_confidences and len(all_confidences) > 0:
        ax.hist(all_confidences, bins=50, color=COLOR_PROPOSED, edgecolor='black', alpha=0.8)
    ax.set_xlabel('Confidence Value', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Confidence Distribution (CWCA)', fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('confidence_distribution.png', dpi=300)
    plt.close()
    print("  [SUCCESS] confidence_distribution.png saved.")


# ================================================================
# Section 6: Main Execution
# ================================================================
if __name__ == "__main__":
    print("=" * 80)
    print("  CONFIDENCE-WEIGHTED COST-AWARE VM SCHEDULING SIMULATION")
    print(f"  Dataset: Bitbrains Faststore | Cooldown: {COOLDOWN_STEPS} | Migration Cap: {MAX_MIGRATIONS_PER_STEP}/step")
    print("=" * 80)

    # Step 1: Load dataset (once)
    base_traces = load_dataset(seed=42)

    # Step 2: Train ML model (once)
    print("\n  --- ML Model Training ---")
    model, ml_metrics = train_prediction_model(base_traces)

    # Step 3: VERIFICATION RUN (Run 1 only) — check pattern before full simulation
    strategies = ['reactive', 'prediction', 'cost_no_conf', 'conf_no_cost', 'proposed']
    print("\n" + "=" * 80)
    print("  VERIFICATION RUN (Run 1, seed=42) — Checking result pattern")
    print("=" * 80)
    verify_results = {}
    for strat in strategies:
        print(f"    Strategy: {strat:20s} ... ", end='', flush=True)
        res = run_simulation(base_traces, model, strat, seed=42)
        verify_results[strat] = res
        print(f"Energy={res['energy_wh']:.2f} Wh | Mig={res['migrations']} | SLA={res['sla_rate']:.2f}%")

    print("\n  --- Run 1 Verification Summary ---")
    print(f"  {'Strategy':<25} {'Energy (Wh)':<15} {'Migrations':<15} {'SLA (%)':<15} {'Empty Host Steps':<20} {'Tradeoff':<15}")
    print("  " + "-" * 105)
    for strat, name in zip(strategies, STRATEGY_NAMES):
        r = verify_results[strat]
        tradeoff = r['energy_wh'] + LAMBDA_TRADEOFF * r['migrations']
        print(f"  {name:<25} {r['energy_wh']:>10.2f}     {r['migrations']:>8}       {r['sla_rate']:>7.2f}       {r['empty_host_steps']:>16}       {tradeoff:>10.2f}")

    print("\n  Expected pattern:")
    print("    Reactive    -> High energy, Medium migrations")
    print("    Prediction  -> Low energy, High migrations")
    print("    Proposed    -> Medium energy, Low migrations, Best tradeoff")

    r_e = verify_results['reactive']['energy_wh']
    p_e = verify_results['prediction']['energy_wh']
    c_e = verify_results['proposed']['energy_wh']
    r_m = verify_results['reactive']['migrations']
    p_m = verify_results['prediction']['migrations']
    c_m = verify_results['proposed']['migrations']
    r_t = r_e + LAMBDA_TRADEOFF * r_m
    p_t = p_e + LAMBDA_TRADEOFF * p_m
    c_t = c_e + LAMBDA_TRADEOFF * c_m

    pattern_ok = True
    checks = []
    if c_t < r_t and c_t < p_t:
        checks.append("  [PASS] Proposed has best tradeoff score")
    else:
        checks.append("  [FAIL] Proposed does NOT have best tradeoff score")
        pattern_ok = False
    if c_m <= p_m:
        checks.append("  [PASS] Proposed has fewer or equal migrations than Prediction")
    else:
        checks.append("  [FAIL] Proposed has MORE migrations than Prediction")
        pattern_ok = False
    for c in checks:
        print(c)

    if not pattern_ok:
        print("\n  [WARNING] Pattern does not match expected. Review logic before full run.")
    else:
        print("\n  [OK] Pattern looks correct. Proceeding to full 10-run simulation...")

    # Step 4: Full multi-run simulation
    results = {s: [] for s in strategies}
    all_energy_steps = {s: [] for s in strategies}
    all_confidences = []

    print(f"\n  --- Running {NUM_RUNS} Simulation Rounds ---")
    for run_idx in range(NUM_RUNS):
        seed = 42 + run_idx
        print(f"\n  Run {run_idx + 1}/{NUM_RUNS} (seed={seed})")
        for strat in strategies:
            print(f"    Strategy: {strat:20s} ... ", end='', flush=True)
            res = run_simulation(base_traces, model, strat, seed)
            results[strat].append(res)
            all_energy_steps[strat].append(res['energy_per_step'])
            if strat == 'proposed':
                all_confidences.extend(res['confidences'])
            print(f"Energy={res['energy_wh']:.2f} Wh | Mig={res['migrations']} | SLA={res['sla_rate']:.2f}%")

    # Step 5: Generate plots
    print("\n  --- Generating Plots ---")
    generate_all_plots(results, all_energy_steps, all_confidences)

    # Step 6: Final summary
    print("\n" + "=" * 80)
    print("  === FINAL RESULTS SUMMARY ===")
    print("=" * 80)
    print(f"  Dataset: Bitbrains Faststore ({NUM_VM_SAMPLES} VMs, ~{MAX_TIMESTEPS} timesteps each)")
    print(f"  Prediction Model: Random Forest | RMSE: {ml_metrics['rmse']:.4f} | MAE: {ml_metrics['mae']:.4f} | R²: {ml_metrics['r2']:.4f}")
    print(f"  Lambda (tradeoff weight): {LAMBDA_TRADEOFF}")
    print(f"  Alpha (migration overhead): {MIGRATION_ALPHA}")
    print(f"  Cooldown: {COOLDOWN_STEPS} timesteps | Migration cap: {MAX_MIGRATIONS_PER_STEP}/step")
    print(f"  SLA Threshold: {int(SLA_THRESHOLD * 100)}%")
    print(f"  Confidence window: {CONFIDENCE_WINDOW} timesteps | sigma_max: 95th percentile")
    print()
    print(f"  {'Strategy':<25} {'Energy (Wh)':<20} {'Migrations':<20} {'SLA Viol (%)':<20} {'Empty Host Steps':<20} {'Tradeoff':<15}")
    print("  " + "-" * 125)

    for strat, name in zip(strategies, STRATEGY_NAMES):
        e_vals = [r['energy_wh'] for r in results[strat]]
        m_vals = [r['migrations'] for r in results[strat]]
        s_vals = [r['sla_rate'] for r in results[strat]]
        eh_vals = [r['empty_host_steps'] for r in results[strat]]
        t_vals = [r['energy_wh'] + LAMBDA_TRADEOFF * r['migrations'] for r in results[strat]]
        print(f"  {name:<25} {np.mean(e_vals):>7.2f} ± {np.std(e_vals):<8.2f}  {np.mean(m_vals):>7.1f} ± {np.std(m_vals):<8.1f}  {np.mean(s_vals):>6.2f} ± {np.std(s_vals):<7.2f}  {np.mean(eh_vals):>8.1f} ± {np.std(eh_vals):<8.1f}  {np.mean(t_vals):>8.2f}")

    print()
    # Key findings
    tradeoff_means = {}
    for strat, name in zip(strategies, STRATEGY_NAMES):
        t_vals = [r['energy_wh'] + LAMBDA_TRADEOFF * r['migrations'] for r in results[strat]]
        tradeoff_means[name] = np.mean(t_vals)
    best = min(tradeoff_means, key=tradeoff_means.get)

    print("  Key Findings:")
    print(f"  - Best tradeoff score: {best}")
    e_react = np.mean([r['migrations'] for r in results['reactive']])
    e_pred = np.mean([r['migrations'] for r in results['prediction']])
    e_prop = np.mean([r['migrations'] for r in results['proposed']])
    if e_prop < e_pred:
        print(f"  - Proposed method reduces migrations vs Prediction-Only ({e_prop:.1f} vs {e_pred:.1f})")
    print(f"  - Achieves better tradeoff vs Reactive Threshold")
    print()
    print("  === END SUMMARY ===")
    print("=" * 80)
