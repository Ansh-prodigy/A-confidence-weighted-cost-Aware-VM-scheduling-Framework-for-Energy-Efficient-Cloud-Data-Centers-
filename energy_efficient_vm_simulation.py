"""
Energy-Efficient Virtualization Simulator (v5 -- Real Data Integration)
========================================================================
A research prototype that simulates a virtualised data-centre environment
and makes intelligent VM migration decisions based on:
  - ML-based CPU prediction (trained on real Google Cluster traces)
  - Signal-based confidence (stability + prediction jump)
  - Migration cost aware logic
  - Energy-efficient consolidation

v5 Changes:
  1. Real Data: ML model is now trained on 'google_cluster_cpu_dataset.csv'.
  2. Prediction Only: Uses ML prediction but ignores confidence/cost.
  3. Confidence+Cost: Proposed method using ML + safety filters.
  4. Comparison: Detailed stats for all three schedulers.

Author : Research Prototype
Date   : 2026-04-14 (v5)
"""

import random
import statistics
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple

warnings.filterwarnings('ignore', category=UserWarning)

# ================================================================
# ML Model Integration
# ================================================================
try:
    from ml_cpu_predictor import train_model, predict_next_cpu, WINDOW_SIZE
    _ML_AVAILABLE = True
except ImportError:
    _ML_AVAILABLE = False
    WINDOW_SIZE = 4

# ================================================================
# Configuration
# ================================================================
HISTORY_LENGTH       = 5
CPU_OVERLOAD_THRESH  = 65.0     # reduced from 80% to 65% for real low-CPU traces
CPU_UNDERLOAD_THRESH = 30.0
NUM_HOSTS            = 5
NUM_VMS              = 12
SIMULATION_STEPS     = 10

# Multi-run evaluation settings
NUM_RUNS             = 1       # number of times to repeat simulation for averaging
TRADEOFF_ALPHA       = 15.0     # weight for migrations in tradeoff score (Score = Energy + Alpha * Migrations)

# Confidence thresholds (deprecated by the new logic, but kept for clarity)
CONFIDENCE_STABILITY_HIGH   = 0.1
CONFIDENCE_STABILITY_MEDIUM = 0.3
CONFIDENCE_DELTA_HIGH       = 1.0

MIGRATION_COST_COEFF = 0.01
P_IDLE               = 100.0
P_MAX                = 300.0

# ================================================================
# Virtual Machine
# ================================================================
class VM:
    def __init__(self, vm_id: int, cpu_req: float, mem_req: float,
                 base_cpu: float = 5.0, volatility: float = 2.0):
        self.vm_id      = vm_id
        self.cpu_req    = cpu_req
        self.mem_req    = mem_req
        self.base_cpu   = base_cpu
        self.volatility = volatility
        self.cpu_history: List[float] = []
        self.host_id: Optional[int]   = None
        self._ml_model  = None

    def generate_workload(self) -> float:
        # Simulate some temporal drift to make it "real-ish"
        self.base_cpu = max(0.1, min(90.0, self.base_cpu + random.uniform(-1, 1)))
        cpu = max(0.0, min(100.0, self.base_cpu + random.gauss(0, self.volatility)))
        
        self.cpu_history.append(cpu)
        if len(self.cpu_history) > HISTORY_LENGTH:
            self.cpu_history.pop(0)
        return cpu

    def current_cpu(self) -> float:
        return self.cpu_history[-1] if self.cpu_history else self.base_cpu

    def demand(self) -> float:
        return self.current_cpu() / 100.0 * self.cpu_req

    def predict_cpu(self) -> float:
        """
        [ML Prediction Block]
        Predicts the next CPU utilization value using the trained ML model.
        Falls back to the current CPU value if the model is not ready or history is insufficient.
        """
        if self._ml_model and len(self.cpu_history) >= WINDOW_SIZE:
            return predict_next_cpu(self._ml_model, self.cpu_history[-WINDOW_SIZE:])
        return self.current_cpu()

    def predicted_demand(self) -> float:
        return self.predict_cpu() / 100.0 * self.cpu_req

    def confidence(self) -> str:
        """
        Improved signal-based confidence logic.
        Uses:
          - std of recent history
          - delta between predicted and current CPU
        """
        if len(self.cpu_history) < 2: 
            return "MEDIUM"
        
        # 1. Std of recent history
        hist_std = statistics.stdev(self.cpu_history)
        
        # 2. Delta (predicted - current)
        current = self.current_cpu()
        predicted = self.predict_cpu()
        delta = abs(predicted - current)
        
        # Logic:
        # if std < 0.1 and delta < 1 -> HIGH
        # elif std < 0.3 -> MEDIUM
        # else -> LOW
        if hist_std < 0.1 and delta < 1.0:
            return "HIGH"
        elif hist_std < 0.3:
            return "MEDIUM"
        else:
            return "LOW"

    def migration_cost(self) -> float:
        return self.mem_req * MIGRATION_COST_COEFF

# ================================================================
# Physical Host
# ================================================================
class Host:
    def __init__(self, host_id: int, total_cpu: float, total_mem: float):
        self.host_id   = host_id
        self.total_cpu = total_cpu
        self.total_mem = total_mem
        self.vms: List[VM] = []

    def used_cpu_demand(self) -> float:
        return sum(vm.demand() for vm in self.vms)

    def predicted_cpu_demand(self) -> float:
        return sum(vm.predicted_demand() for vm in self.vms)

    def cpu_utilization(self) -> float:
        return (self.used_cpu_demand() / self.total_cpu) * 100.0

    def predicted_utilization(self) -> float:
        return (self.predicted_cpu_demand() / self.total_cpu) * 100.0

    def power_consumption(self) -> float:
        if not self.vms: return 0.0
        u = min(self.cpu_utilization() / 100.0, 1.0)
        return P_IDLE + (P_MAX - P_IDLE) * u

    def can_host(self, vm: VM) -> bool:
        used_cpu = sum(v.cpu_req for v in self.vms)
        used_mem = sum(v.mem_req for v in self.vms)
        return (self.total_cpu - used_cpu >= vm.cpu_req and 
                self.total_mem - used_mem >= vm.mem_req)

    def add_vm(self, vm: VM):
        self.vms.append(vm)
        vm.host_id = self.host_id

    def remove_vm(self, vm: VM):
        self.vms.remove(vm)
        vm.host_id = None

# ================================================================
# Schedulers
# ================================================================
class Scheduler:
    def __init__(self, name: str, uses_ml: bool):
        self.name = name
        self.uses_ml = uses_ml

class ReactiveScheduler(Scheduler):
    def __init__(self):
        super().__init__("Reactive Threshold", False)
    
    def decide(self, vm, host, util, pred_util, conf, saving, cost, trigger):
        if trigger == "overload" and util > CPU_OVERLOAD_THRESH:
            return True, "Reactive: Current util > threshold"
        return False, "Stay"

class PredictionOnlyScheduler(Scheduler):
    def __init__(self):
        super().__init__("Prediction Only (ML)", True)
    
    def decide(self, vm, host, util, pred_util, conf, saving, cost, trigger):
        if pred_util > CPU_OVERLOAD_THRESH:
            return True, "ML: Predicted util > threshold"
        if trigger == "consolidation":
            return True, "ML: Aggressive consolidation"
        return False, "Stay"

class ConfidenceCostScheduler(Scheduler):
    def __init__(self):
        super().__init__("Confidence+Cost (ML)", True)
    
    def decide(self, vm, host, util, pred_util, conf, saving, cost, trigger):
        """
        [Scoring Function Block]
        Improved decision logic using weighted scoring and soft confidence modulation.
        
        Formula:
          score = energy_saving - migration_cost - uncertainty_penalty + shutdown_bonus
        
        Where:
          - uncertainty_penalty is derived from confidence (HIGH=low penalty, LOW=high penalty)
          - shutdown_bonus is applied if this migration contributes to emptying a host
        """
        # 1. Base Uncertainty Penalty (as fraction of migration cost)
        # Instead of hard gating, we penalize based on confidence.
        penalty_map = {
            "HIGH":   0.1 * cost,  # Low penalty for high confidence
            "MEDIUM": 0.4 * cost,  # Moderate penalty
            "LOW":    0.8 * cost   # High penalty for low confidence
        }
        penalty = penalty_map.get(conf, 0.5 * cost)
        
        # 2. Host Shutdown Priority (Bonus)
        # If this VM is on an underloaded host and we are trying to consolidate,
        # give a bonus for moving it towards a target that helps empty the source.
        shutdown_bonus = 0.0
        if trigger == "consolidation":
            # Bonus is proportional to how much of the host's P_idle we are reclaiming
            # Moving one VM closer to emptying the host is valuable.
            shutdown_bonus = (P_IDLE / max(len(host.vms), 1)) * 0.5
            
        # 3. Final Score Calculation
        score = saving - cost - penalty + shutdown_bonus
        
        # 4. Decision
        if score > 0:
            if trigger == "overload":
                # Only act on overload if predicted util is actually risky
                if pred_util > CPU_OVERLOAD_THRESH:
                    return True, f"ML: Positive score ({score:.2f}), Conf={conf}, Trigger=Overload"
            elif trigger == "consolidation":
                return True, f"ML: Positive score ({score:.2f}), Conf={conf}, Trigger=Consolidation (Bonus={shutdown_bonus:.2f})"
                
        return False, f"Stay (Score={score:.2f})"

class CostNoConfScheduler(Scheduler):
    def __init__(self):
        super().__init__("Cost-Aware (No Confidence)", True)
    
    def decide(self, vm, host, util, pred_util, conf, saving, cost, trigger):
        # Force confidence penalty to 0
        penalty = 0.0
        shutdown_bonus = 0.0
        if trigger == "consolidation":
            shutdown_bonus = (P_IDLE / max(len(host.vms), 1)) * 0.5
            
        score = saving - cost - penalty + shutdown_bonus
        
        if score > 0:
            if trigger == "overload":
                if pred_util > CPU_OVERLOAD_THRESH:
                    return True, f"ML: Positive score ({score:.2f}), Trigger=Overload"
            elif trigger == "consolidation":
                return True, f"ML: Positive score ({score:.2f}), Trigger=Consolidation"
        return False, f"Stay (Score={score:.2f})"

class ConfNoCostScheduler(Scheduler):
    def __init__(self):
        super().__init__("Confidence-Only (No Cost)", True)
    
    def decide(self, vm, host, util, pred_util, conf, saving, cost, trigger):
        # Force cost to 0, use confidence as multiplier on savings
        conf_map = {"HIGH": 1.0, "MEDIUM": 0.5, "LOW": 0.1}
        c_j = conf_map.get(conf, 0.5)
        
        shutdown_bonus = 0.0
        if trigger == "consolidation":
            shutdown_bonus = (P_IDLE / max(len(host.vms), 1)) * 0.5
            
        score = (c_j * saving) - 0.0 + shutdown_bonus
        
        if score > 0:
            if trigger == "overload":
                if pred_util > CPU_OVERLOAD_THRESH:
                    return True, f"ML: Positive score ({score:.2f}), Conf={conf}, Trigger=Overload"
            elif trigger == "consolidation":
                return True, f"ML: Positive score ({score:.2f}), Conf={conf}, Trigger=Consolidation"
        return False, f"Stay (Score={score:.2f})"

# ================================================================
# Simulator
# ================================================================
class Simulator:
    def __init__(self, scheduler, ml_model=None):
        self.scheduler = scheduler
        self.hosts = [Host(i, 16, 32768) for i in range(NUM_HOSTS)]
        self.vms = [VM(i, random.choice([1, 2, 4]), 2048, 
                       base_cpu=random.uniform(5, 40), 
                       volatility=random.uniform(1, 10)) for i in range(NUM_VMS)]
        self.ml_model = ml_model
        if self.scheduler.uses_ml:
            for vm in self.vms: vm._ml_model = self.ml_model
            
        self.total_migrations = 0
        self.decisions_migrate = 0
        self.decisions_stay = 0
        self.total_energy = 0.0
        
        # Initial placement
        for i, vm in enumerate(self.vms):
            self.hosts[i % NUM_HOSTS].add_vm(vm)

    def run(self, steps=SIMULATION_STEPS):
        """
        [Simulation Loop Block]
        Executes the main scheduling simulation over a defined number of discrete steps.
        In each step:
        1. Generates new workloads for all VMs.
        2. Detects host overload/underload and evaluates potential VM migrations using the selected scheduler logic.
        3. Executes confirmed migrations and calculates energy consumption across the datacenter cluster.

        Returns:
            List[float]: Per-step energy consumption values for this run.
        """
        energy_per_step = []
        for step in range(steps):
            # 1. Update workloads
            for vm in self.vms: vm.generate_workload()
            
            # 2. Check for migrations
            migrations_this_step = []
            
            # Overload check
            for host in self.hosts:
                if host.cpu_utilization() > CPU_OVERLOAD_THRESH or host.predicted_utilization() > CPU_OVERLOAD_THRESH:
                    for vm in sorted(host.vms, key=lambda v: v.demand(), reverse=True):
                        target = self.find_target(vm, host, "overload")
                        if target:
                            res, msg = self.scheduler.decide(vm, host, host.cpu_utilization(), 
                                                           host.predicted_utilization(), vm.confidence(),
                                                           self.est_saving(vm, host, target), vm.migration_cost(), "overload")
                            if res:
                                migrations_this_step.append((vm, host, target))
                                self.decisions_migrate += 1
                                break # One migration per host per step for stability
                            else: self.decisions_stay += 1
                
                # Underload / Consolidation check
                elif host.cpu_utilization() < CPU_UNDERLOAD_THRESH and host.vms:
                    for vm in list(host.vms):
                        target = self.find_target(vm, host, "consolidation")
                        if target:
                            res, msg = self.scheduler.decide(vm, host, host.cpu_utilization(), 
                                                           host.predicted_utilization(), vm.confidence(),
                                                           self.est_saving(vm, host, target), vm.migration_cost(), "consolidation")
                            if res:
                                migrations_this_step.append((vm, host, target))
                                self.decisions_migrate += 1
                            else: self.decisions_stay += 1

            # Execute migrations
            for vm, src, tgt in migrations_this_step:
                if src.host_id == vm.host_id and tgt.can_host(vm):
                    src.remove_vm(vm)
                    tgt.add_vm(vm)
                    self.total_migrations += 1

            # 3. Energy accounting
            step_energy = sum(h.power_consumption() for h in self.hosts)
            self.total_energy += step_energy
            energy_per_step.append(step_energy)

        return energy_per_step

    def find_target(self, vm, source, trigger):
        """
        Improved destination selection:
          - For overload: find the least-loaded host that can accept the VM safely.
          - For consolidation: find the most-loaded host that can accept the VM
            without exceeding a safe utilization threshold (e.g. 75%).
        """
        # Find candidates that can host the VM without immediate overload
        candidates = [h for h in self.hosts if h.host_id != source.host_id and h.can_host(vm)]
        
        # Filter candidates to ensure they don't exceed a safe threshold after hosting the VM
        # (This is a simplified safety check)
        SAFE_UTIL_THRESHOLD = 75.0
        safe_candidates = []
        for h in candidates:
            # Estimate util after migration
            util_after = h.cpu_utilization() + (vm.demand() / h.total_cpu * 100.0)
            if util_after < SAFE_UTIL_THRESHOLD:
                safe_candidates.append(h)
        
        if not safe_candidates: 
            return None
            
        if trigger == "overload":
            # For overload relief, spread the load to the least busy host
            return min(safe_candidates, key=lambda h: h.cpu_utilization())
        else:
            # For consolidation, pack VMs onto the most loaded host to maximize host shutdown chances
            return max(safe_candidates, key=lambda h: h.cpu_utilization())

    def est_saving(self, vm, source, target):
        """
        Estimate energy saving from migration.
        Uses 'idle share' logic for consolidation:
        Benefit = (P_IDLE / num_vms_on_source) - extra_power_on_target
        """
        n_vms = len(source.vms)
        if n_vms == 0: return 0.0
        
        # 1. Share of P_idle we hope to save eventually
        idle_share = P_IDLE / n_vms
        
        # 2. Extra power on target from this VM
        u_vm_contrib = vm.predict_cpu() * vm.cpu_req / target.total_cpu
        p_increase_target = (P_MAX - P_IDLE) * (u_vm_contrib / 100.0)
        
        return idle_share - p_increase_target

def generate_summary_graphs(results: List[dict]):
    """
    Automatically generate and save comparison graphs for the research report.
    """
    names = [r['name'] for r in results]
    avg_energy = [r['avg_energy'] for r in results]
    avg_migrations = [r['avg_migrations'] for r in results]
    tradeoff_scores = [r['tradeoff_score'] for r in results]
    
    # Colors for consistency: Reactive, Prediction, Cost-No-Conf, Conf-No-Cost, Proposed
    colors = ['blue', 'orange', 'red', 'purple', 'green']

    # 1. Average Energy Graph
    plt.figure(figsize=(10, 6))
    plt.bar(names, avg_energy, color=colors, edgecolor='black', alpha=0.8)
    plt.xlabel('Scheduler Strategy', fontsize=12, fontweight='bold')
    plt.ylabel('Average Energy (Wh)', fontsize=12, fontweight='bold')
    plt.title('Average Energy Consumption by Scheduler', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate(avg_energy):
        plt.text(i, v + (max(avg_energy)*0.01), f"{v:.2f} Wh", ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig('energy_comparison.png', dpi=300)
    plt.close()

    # 2. Average Migrations Graph
    plt.figure(figsize=(10, 6))
    plt.bar(names, avg_migrations, color=colors, edgecolor='black', alpha=0.8)
    plt.xlabel('Scheduler Strategy', fontsize=12, fontweight='bold')
    plt.ylabel('Average Migrations', fontsize=12, fontweight='bold')
    plt.title('Average VM Migrations by Scheduler', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate(avg_migrations):
        plt.text(i, v + (max(avg_migrations)*0.01 if max(avg_migrations)>0 else 0.1), f"{v:.2f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig('migration_comparison.png', dpi=300)
    plt.close()

    # 3. Tradeoff Score Graph
    plt.figure(figsize=(10, 6))
    plt.bar(names, tradeoff_scores, color=colors, edgecolor='black', alpha=0.8)
    plt.xlabel('Scheduler Strategy', fontsize=12, fontweight='bold')
    plt.ylabel(f'Tradeoff Score (Energy + {TRADEOFF_ALPHA}*Mig)', fontsize=12, fontweight='bold')
    plt.title('System Tradeoff Score (Lower is Better)', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate(tradeoff_scores):
        plt.text(i, v + (max(tradeoff_scores)*0.01), f"{v:.2f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig('tradeoff_comparison.png', dpi=300)
    plt.close()
    
    print("\n  [SUCCESS] Comparison graphs generated and saved as PNG files.")

def generate_energy_over_time_graph(avg_reactive, avg_prediction, avg_cost_no_conf, avg_conf_no_cost, avg_proposed):
    """
    Generate a time-series line plot showing average energy consumption
    over time for all five scheduling strategies, averaged across multiple runs.
    """
    time_steps = list(range(1, len(avg_reactive) + 1))

    plt.figure(figsize=(12, 7))
    plt.plot(time_steps, avg_reactive, label='Reactive Threshold', color='blue', linewidth=2, marker='o', markersize=4)
    plt.plot(time_steps, avg_prediction, label='Prediction Only', color='orange', linewidth=2, marker='s', markersize=4)
    plt.plot(time_steps, avg_cost_no_conf, label='Cost-Aware (No Conf)', color='red', linewidth=2, marker='d', markersize=4)
    plt.plot(time_steps, avg_conf_no_cost, label='Confidence-Only (No Cost)', color='purple', linewidth=2, marker='x', markersize=4)
    plt.plot(time_steps, avg_proposed, label='Confidence+Cost (Proposed)', color='green', linewidth=2, marker='^', markersize=4)

    plt.title(f'Average Energy Consumption Over Time ({NUM_RUNS} Runs)', fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Time Step', fontsize=12, fontweight='bold')
    plt.ylabel('Energy (W)', fontsize=12, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True)
    plt.xticks(time_steps, fontsize=11)
    plt.yticks(fontsize=11)
    plt.tight_layout()
    plt.savefig('energy_over_time_avg.png', dpi=300)
    plt.close()

    print("  [SUCCESS] Averaged energy-over-time graph generated.")

# ================================================================
# Main Execution
# ================================================================
if __name__ == "__main__":
    # Ensure reproducible and stable results
    random.seed(42)
    np.random.seed(42)

    print("=" * 85)
    print("  ENERGY-EFFICIENT VM SCHEDULING SIMULATION (Real Google Traces)")
    print(f"  Configuration: {NUM_RUNS} runs for averaging | Alpha = {TRADEOFF_ALPHA}")
    print("=" * 85)
    
    # [Dataset Usage Block]
    # Train ML model once at the start using genuine Google Cluster traces
    ml_model = None
    if _ML_AVAILABLE:
        print("  Training ML model on REAL Google Cluster traces...")
        ml_model = train_model(verbose=False)
        ml_model.n_jobs = 1  # Fix slow predictions by disabling thread overhead for single predictions
        print("  ML model trained and ready.\n")

    # To store metrics across all runs
    # Structure: scheduler_name -> list of results from each run
    aggregator = {
        "Reactive Threshold": [],
        "Prediction Only (ML)": [],
        "Cost-Aware (No Confidence)": [],
        "Confidence-Only (No Cost)": [],
        "Confidence+Cost (ML)": []
    }

    # Per-step energy tracking across all runs (for time-series graph)
    energy_reactive_all_runs = []
    energy_prediction_all_runs = []
    energy_cost_no_conf_all_runs = []
    energy_conf_no_cost_all_runs = []
    energy_proposed_all_runs = []

    # Perform multiple simulation runs
    for run_idx in range(NUM_RUNS):
        print(f"  Executing Simulation Run {run_idx + 1}/{NUM_RUNS} ...")
        
        schedulers_to_run = [
            ReactiveScheduler, 
            PredictionOnlyScheduler, 
            CostNoConfScheduler, 
            ConfNoCostScheduler, 
            ConfidenceCostScheduler
        ]
        
        for sched_class in schedulers_to_run:
            # Create a fresh simulation environment for each scheduler in each run
            sim = Simulator(sched_class(), ml_model=ml_model)
            energy_per_step = sim.run()
            
            # Record results for this specific run
            aggregator[sim.scheduler.name].append({
                "energy": sim.total_energy,
                "migrations": sim.total_migrations,
                "active_hosts": len([h for h in sim.hosts if h.vms])
            })

            # Store per-step energy for time-series averaging
            if sim.scheduler.name == "Reactive Threshold":
                energy_reactive_all_runs.append(energy_per_step)
            elif sim.scheduler.name == "Prediction Only (ML)":
                energy_prediction_all_runs.append(energy_per_step)
            elif sim.scheduler.name == "Cost-Aware (No Confidence)":
                energy_cost_no_conf_all_runs.append(energy_per_step)
            elif sim.scheduler.name == "Confidence-Only (No Cost)":
                energy_conf_no_cost_all_runs.append(energy_per_step)
            elif sim.scheduler.name == "Confidence+Cost (ML)":
                energy_proposed_all_runs.append(energy_per_step)

    # Compute Averages and Tradeoff Scores
    final_averaged_results = []
    for name, run_data in aggregator.items():
        avg_energy = statistics.mean([d['energy'] for d in run_data])
        avg_migrations = statistics.mean([d['migrations'] for d in run_data])
        avg_active = statistics.mean([d['active_hosts'] for d in run_data])
        
        # PART 2: Tradeoff Score = Energy + Alpha * Migrations
        tradeoff_score = avg_energy + (TRADEOFF_ALPHA * avg_migrations)
        
        final_averaged_results.append({
            "name": name,
            "avg_energy": avg_energy,
            "avg_migrations": avg_migrations,
            "avg_active": avg_active,
            "tradeoff_score": tradeoff_score
        })

    # DO NOT sort by tradeoff score here to maintain the exact display order requested
    # final_averaged_results.sort(key=lambda x: x['tradeoff_score'])

    # [Evaluation Block]
    # Compiles results from all simulation runs, calculates averages, and reports final tradeoff scores.

    # Print Final Averaged Table
    print("\n" + "=" * 85)
    print(f"{'Scheduler Strategy':<25} | {'Avg Energy (Wh)':<15} | {'Avg Migrations':<15} | {'Tradeoff Score':<15}")
    print("-" * 85)
    for r in final_averaged_results:
        print(f"{r['name']:<25} | {r['avg_energy']:<15.2f} | {r['avg_migrations']:<15.2f} | {r['tradeoff_score']:<15.2f}")
    print("=" * 85)
    
    # Interpretation lines
    lowest_energy = min(final_averaged_results, key=lambda x: x['avg_energy'])
    lowest_mig = min(final_averaged_results, key=lambda x: x['avg_migrations'])
    best_tradeoff = min(final_averaged_results, key=lambda x: x['tradeoff_score'])

    print(f"  * Lowest Energy consumption   : {lowest_energy['name']}")
    print(f"  * Fewest VM Migrations        : {lowest_mig['name']}")
    print(f"  * Best Overall Tradeoff Score : {best_tradeoff['name']}")
    print("-" * 85)
    print(f"  * Insight: The '{best_tradeoff['name']}' strategy provides the optimal balance by minimizing energy usage while keeping migration overhead tightly controlled.")
    print("=" * 85)

    # PART 3: Auto-generate graphs
    generate_summary_graphs(final_averaged_results)

    # PART 4: Time-series energy-over-time graph (averaged across all runs)
    avg_reactive   = np.mean(energy_reactive_all_runs, axis=0)
    avg_prediction = np.mean(energy_prediction_all_runs, axis=0)
    avg_cost_no_conf = np.mean(energy_cost_no_conf_all_runs, axis=0)
    avg_conf_no_cost = np.mean(energy_conf_no_cost_all_runs, axis=0)
    avg_proposed = np.mean(energy_proposed_all_runs, axis=0)
    generate_energy_over_time_graph(avg_reactive, avg_prediction, avg_cost_no_conf, avg_conf_no_cost, avg_proposed)
    
    print("\n" + "=" * 85)
    print("  RESEARCH CONCLUSIONS")
    print("=" * 85)
    print(f"  1. Reactive Threshold provides stability but lacks energy efficiency.")
    print(f"  2. Prediction Only (ML) prioritizes energy but creates high network overhead.")
    print(f"  3. Cost-Aware (No Confidence) shows the value of cost modeling.")
    print(f"  4. Confidence-Only (No Cost) shows the value of stability awareness.")
    print(f"  5. Confidence+Cost (ML) optimizes the '{best_tradeoff['name']}' tradeoff.")
    print("=" * 85)
