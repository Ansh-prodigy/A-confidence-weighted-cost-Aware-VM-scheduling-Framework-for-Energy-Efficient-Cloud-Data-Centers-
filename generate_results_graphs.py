import matplotlib.pyplot as plt
import numpy as np

# Data from simulation results
schedulers = ['Reactive\nThreshold', 'Prediction\nOnly (ML)', 'Confidence\n+Cost (ML)']
energy = [5906.16, 2430.87, 3385.06]
migrations = [0, 111, 53]

# Colors for consistency
colors = ['#ff9999', '#66b3ff', '#99ff99']

# 1. Bar chart: Total Energy vs Scheduler
plt.figure(figsize=(10, 6))
plt.bar(schedulers, energy, color=colors, edgecolor='black', alpha=0.8)
plt.ylabel('Total Energy (Wh)', fontsize=12, fontweight='bold')
plt.title('Total Energy Consumption Comparison', fontsize=14, fontweight='bold', pad=20)
plt.grid(axis='y', linestyle='--', alpha=0.6)

# Add values on top of bars
for i, v in enumerate(energy):
    plt.text(i, v + 50, f"{v:.2f}", ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('energy_comparison.png', dpi=300)
print("Saved: energy_comparison.png")

# 2. Bar chart: Total Migrations vs Scheduler
plt.figure(figsize=(10, 6))
plt.bar(schedulers, migrations, color=colors, edgecolor='black', alpha=0.8)
plt.ylabel('Total Migrations', fontsize=12, fontweight='bold')
plt.title('Total VM Migrations Comparison', fontsize=14, fontweight='bold', pad=20)
plt.grid(axis='y', linestyle='--', alpha=0.6)

# Add values on top of bars
for i, v in enumerate(migrations):
    plt.text(i, v + 1, f"{int(v)}", ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('migration_comparison.png', dpi=300)
print("Saved: migration_comparison.png")
