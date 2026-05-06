# CWCA: A Confidence-Weighted Cost-Aware Virtual Machine Scheduling Framework for Energy-Efficient Cloud Data Centers

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

## 📖 Overview

Energy inefficiency remains a critical challenge in modern cloud data centers. Traditional approaches to Virtual Machine (VM) scheduling often rely on reactive thresholds or simplistic machine learning predictions. These methods fail because they treat all predictions equally—ignoring the model's certainty—and frequently trigger migrations that cost more energy than they save.

**CWCA** introduces a novel, proactive VM scheduling framework that balances energy conservation with strict Service Level Agreements (SLAs). By integrating **confidence-aware decision making** with **cost-aware migration filtering**, CWCA ensures that VMs are only migrated when the system is highly confident in an impending overload *and* the long-term energy savings outweigh the immediate migration penalty.

## ✨ Key Features

*   **Random Forest Workload Prediction:** Robust, non-linear forecasting of future CPU utilization based on historical traces.
*   **Confidence Estimation:** Dynamically evaluates prediction reliability using rolling variance, ensuring decisions are weighted by certainty.
*   **Multi-Dimensional Migration Cost:** A holistic cost model that penalizes migrations based on memory footprint, CPU volatility, and recent migration history.
*   **Unified Decision Function:** Intelligently combines raw predictions, confidence scores, and migration costs to execute optimal scheduling actions.
*   **Ablation Study Validation:** Scientifically proves the necessity of both confidence and cost components through rigorous comparative analysis.

## 🏗 System Architecture

The CWCA pipeline consists of four primary stages:
1.  **Data Ingestion & Profiling:** Streaming real-world VM metrics.
2.  **ML Prediction Engine:** Forecasting utilization and calculating confidence intervals.
3.  **Cost Evaluation Matrix:** Assessing the multi-dimensional penalty of moving a VM.
4.  **Decision & Actuation:** Executing the unified scheduling policy to consolidate hosts or migrate VMs.

![Architecture](architecture.png)

## 🧮 Mathematical Formulation

Our framework relies on three core mathematical pillars:

### 1. Confidence Score ($C$)
Derived from the inverse of the rolling prediction variance, scaled to $[0, 1]$. Higher variance implies lower confidence.
$$C_t = \max\left(0, 1 - \alpha \cdot \text{Var}(\text{Error}_{t-k:t})\right)$$

### 2. Migration Cost ($M$)
A weighted sum of the normalized memory footprint ($m$), CPU volatility ($v$), and a temporal penalty for frequent migrations ($h$).
$$M_t = w_1 \cdot m + w_2 \cdot v + w_3 \cdot h$$

### 3. Decision Function ($D$)
A migration is only triggered if the predicted utilization ($U_{pred}$) adjusted by confidence exceeds the upper threshold ($T_{upper}$), and the anticipated benefit exceeds the migration cost.
$$D(t) = \begin{cases} \text{Migrate}, & \text{if } (U_{pred} \cdot C_t > T_{upper}) \land (M_t < \lambda) \\ \text{Hold}, & \text{otherwise} \end{cases}$$

## 📊 Dataset

This framework is validated using the **GWA-T-12 Bitbrains** dataset, representing realistic, highly variable cloud workloads.

*   **Source:** Real-world enterprise VM traces from Bitbrains' fastStorage architecture.
*   **Scale:** Evaluated over hundreds of VMs across thousands of timesteps.
*   **Download Link:** [https://www.kaggle.com/datasets/gauravdhamane/gwa-bitbrains](https://www.kaggle.com/datasets/gauravdhamane/gwa-bitbrains)

### How to Download & Place the Dataset
1. Visit the Kaggle link above.
2. Click on the **Download** button to get the dataset archive (`archive.zip`).
3. Extract the downloaded zip file.
4. Locate the `fastStorage` folder inside the extracted contents.
5. Create an `archive` directory at the root of this project (if it doesn't exist).
6. Place the extracted `fastStorage` folder inside the `archive` directory. The structure should look like this:
   `archive/fastStorage/`

## ⚙️ Experimental Setup

*   **Tools:** Python, `pandas`, `scikit-learn`, `matplotlib`, `numpy`
*   **Infrastructure Context:** Simulated heterogeneous hosts and VMs mapping to Bitbrains hardware specifications.
*   **Key Parameters:**
    *   CPU Upper Threshold: 80%
    *   CPU Lower Threshold: 20%
    *   Cost Threshold ($\lambda$): Dynamic
    *   Confidence Tuning ($\alpha$): 0.5

## 📈 Evaluation Metrics

The framework's performance is measured against four critical vectors:
1.  **Energy Consumption (kWh):** Total power draw of active and idle hosts.
2.  **VM Migrations:** Total count of migrations triggered (lower is better for stability).
3.  **SLA Violations (%):** Percentage of time VMs experience resource starvation (CPU > 100%).
4.  **Tradeoff Score:** A composite metric evaluating the balance between energy savings and migration overhead.

## 🏆 Results Summary

CWCA significantly outperforms baseline and standalone methods:
*   **Lowest Energy Consumption:** Optimized host consolidation without aggressive thrashing.
*   **~40% Migration Reduction:** Cost-aware filtering prevents unnecessary "ping-pong" migrations.
*   **Best Tradeoff Score:** Achieves the optimal balance between SLA adherence and energy efficiency.
*   **Ablation Validation:** Proves that removing either the confidence or cost modules severely degrades system stability.

## 📁 Project Structure

```text
virtualisation/
│── archive/                 # Raw Bitbrains dataset
│── __pycache__/             # Compiled Python files
│── .venv/                   # Virtual environment
│── bitbrains_vm_simulation.py       # Core simulation engine
│── energy_efficient_vm_simulation.py# Baseline simulation engine
│── extract_cluster_data.py          # Data preprocessing scripts
│── ml_cpu_predictor.py              # ML and confidence models
│── generate_results_graphs.py       # Visualization scripts
│── requirements.txt         # Project dependencies
│── README.md                # Project documentation
```

## 🚀 Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Ansh-Agnihotri-07/A-confidence-weighted-cost-Aware-VM-scheduling-Framework-for-Energy-Efficient-Cloud-Data-Centers-.git
cd A-confidence-weighted-cost-Aware-VM-scheduling-Framework-for-Energy-Efficient-Cloud-Data-Centers-
pip install -r requirements.txt
```

## 💻 Usage

To run the complete pipeline—including training the ML models, running the simulation, and generating results—execute the main simulation script:

```bash
python bitbrains_vm_simulation.py
```

This script handles:
1.  **Training:** Fits the Random Forest model on historical traces.
2.  **Simulation:** Runs the VM scheduling loop across different strategies (Baseline, Confidence-Only, Cost-Only, CWCA).
3.  **Results:** Outputs statistical summaries and generates visualization PNGs.

## 📉 Visualizations

### Energy Consumption
![Energy](energy_comparison.png)

### Migration Overhead
![Migration](migration_comparison.png)

## 🔬 Ablation Study Insights

To scientifically validate the CWCA framework, an ablation study isolated its core components:
*   **Without Confidence:** Relying purely on raw ML predictions led to a massive increase in unnecessary migrations, as the system reacted to highly uncertain anomaly spikes.
*   **Without Cost:** Ignoring migration penalties resulted in aggressive consolidation, slightly increasing energy savings but devastating network overhead and SLA compliance.
*   **Conclusion:** Only the combined **CWCA** approach successfully mitigates both false positives (via confidence) and unprofitable migrations (via cost).

## 🔮 Future Work

*   **Multi-Resource Scheduling:** Expanding the cost model and predictions to include Network I/O and Disk Bandwidth.
*   **Online Learning:** Implementing continuous model updating to adapt to concept drift in real-time.
*   **Orchestrator Integration:** Porting the scheduling logic into a Kubernetes scheduler plugin or OpenStack Nova filter.

## 🤝 Contributing

Contributions are welcome! If you have ideas for improvements:
1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

## ✍️ Author

**Ansh Agnihotri**
*   Email: anshagnihotri2004@gmail.com
*   GitHub: [@Ansh-Agnihotri-07](https://github.com/Ansh-Agnihotri-07)
