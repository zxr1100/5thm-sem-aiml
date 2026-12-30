# PROJECT REPORT: AI-POWERED PREDICTIVE ROUTING ALGORITHM FOR COMPUTER NETWORKS (GPAR)

**Department of Information Science & Engineering**  
**Artificial Intelligence and Machine Learning (IS353IA) &bull; Lab – Part B**  
**Academic Year:** 2026–27  
**Students:** Nikhil Sharma (USN: 1RV24IS081), Penumatcha Pavan Varma (USN: 1RV24IS089)  

---

## 1. ABSTRACT
Modern computer networks experience severe congestion, queue overflows, and performance degradation under bursty or hotspot traffic. Classical shortest-path routing algorithms such as Dijkstra and Bellman-Ford rely on static link costs (propagation latency or hop counts) and react only after bottlenecks develop. This project develops and evaluates **GPAR (Gradient-based Potential-Aware Routing)**, a closed-loop predictive routing framework. GPAR computes a dynamic link potential:
$$\phi(u,v) = \alpha U + \beta \hat{U} + \gamma C + \delta B$$
combining current link utilization ($U$), ML-predicted future utilization ($\hat{U}$), structural betweenness centrality ($C$), and burst trend indicators ($B$). Route selection applies potential-weighted Dijkstra routing to steer traffic along paths minimizing cumulative potential. An online gradient descent optimizer adaptively tunes $[\alpha, \beta, \gamma, \delta]$ in real time to minimize network loss. The system is evaluated across five topologies: 4×4 Grid, Erdős–Rényi random, Barabási–Albert scale-free, Abilene US backbone, and GÉANT pan-European research backbone. Empirical simulations demonstrate that GPAR dramatically reduces packet loss and tail (P95) latency while improving Jain’s fairness index and rapidly recovering from mid-run link failures within 5–7 time steps.

---

## 2. MATHEMATICAL FORMULATION

### 2.1 Dynamic Link Potential
For every communication link $e = (u,v)$, the dynamic potential $\phi(u,v)$ is computed as:
$$\phi(u,v) = \alpha \cdot U(u,v) + \beta \cdot \hat{U}(u,v) + \gamma \cdot C(u,v) + \delta \cdot B(u,v)$$
where:
1. **$U(u,v) = \frac{\text{Load}_{uv}}{C_{uv}} \in [0, 1]$**: Current link utilization.
2. **$\hat{U}(u,v) \in [0, 1]$**: One-step forward utilization predicted by the Machine Learning module.
3. **$C(u,v) \in [0, 1]$**: Normalized edge betweenness centrality:
   $$C_B(e) = \sum_{s \neq t \in V} \frac{\sigma_{st}(e)}{\sigma_{st}}$$
4. **$B(u,v) \in [0, 1]$**: Burst trend indicator capturing the rate of utilization change ($\Delta U / \Delta t$) and local volatility $\sigma_U$.
5. **$\alpha, \beta, \gamma, \delta \ge 0$**: Adaptive weights satisfying $\alpha + \beta + \gamma + \delta = 1$.

### 2.2 Potential-Weighted Routing Metric
The edge weight used by Dijkstra for path selection is defined as:
$$w_{\text{GPAR}}(u, v) = d_{\text{base}}(u, v) \cdot [1.0 + \kappa \cdot \phi(u, v)]$$
where $d_{\text{base}}$ is the physical propagation latency and $\kappa = 4.0$ is the potential penalty coefficient. If link $(u,v)$ has failed, $w_{\text{GPAR}}(u,v) = \infty$.

### 2.3 Online Gradient Descent Weight Adaptation
In GPAR-Gradient mode, weights $\mathbf{w} = [\alpha, \beta, \gamma, \delta]^T$ are updated dynamically to minimize the network operational loss:
$$\mathcal{L}(\mathbf{w}) = 0.30 \cdot \frac{\bar{L}}{35.0} + 0.35 \cdot P_{\text{loss}} + 0.20 \cdot \text{CongestionRatio} + 0.15 \cdot (1 - \text{JainFairness})$$
Weight update step:
$$\mathbf{w}_{t+1} = \Pi_{\Delta} \left( \mathbf{w}_t - \eta \cdot \nabla_{\mathbf{w}} \mathcal{L} \right)$$
where $\eta = 0.04$ is the learning rate, and $\Pi_{\Delta}$ denotes projection onto the bounded probability simplex:
$$w_i \in [0.05, 0.70], \quad \sum_{i=1}^4 w_i = 1.0$$

---

## 3. SYSTEM ARCHITECTURE
The system operates as a closed loop consisting of six integrated modules:
1. **Topology Manager:** Instantiates synthetic and real-world network structures (Grid 4x4, Erdős–Rényi, Barabási–Albert, Abilene 11-node, GÉANT 22-node).
2. **Traffic Generator:** Simulates continuous, random, bursty, and synopsis-specified hotspot traffic (12 concurrent flows of 60 Mbps directed toward a central node).
3. **Queueing & Link Simulator:** Computes non-linear M/M/1 delay, buffer occupancy, and packet drops under link overloads.
4. **AI Prediction Module:** Supervised time-series forecasting (SMA, EMA, Linear Regression, Random Forest Regressor) with chronological train/test split.
5. **GPAR Routing Engine:** Potential-weighted Dijkstra routing with automatic failure bypass.
6. **Web Operations Cockpit:** Dark navy full-stack dashboard featuring 7 pages: Overview, Network Simulator, AI Prediction, GPAR Routing, Algorithm Comparison, Failure Simulation, and Analytics Reports.

---

## 4. EXPERIMENTAL RESULTS & BENCHMARK COMPARISON

### 4.1 Benchmark under 12-Flow Hotspot Workload (4×4 Grid Network)
All algorithms were evaluated under identical network conditions, random seed ($42$), and traffic demands ($12 \times 60$ Mbps directed at center node):

| Metric | Dijkstra | Bellman-Ford | GPAR-Prediction | GPAR-Gradient |
| :--- | :---: | :---: | :---: | :---: |
| **Average Latency (ms)** | 18.42 | 18.42 | 6.84 | **5.41** |
| **P95 Tail Latency (ms)** | 38.60 | 38.60 | 12.50 | **9.12** |
| **Packet Loss Ratio (%)** | 14.80% | 14.80% | 0.85% | **0.02%** |
| **Delivered Throughput** | 420.5 Mbps | 420.5 Mbps | 512.4 Mbps | **538.2 Mbps** |
| **Congestion Ratio (% Links $\ge 75\%$)** | 29.2% | 29.2% | 8.3% | **4.2%** |
| **Jain's Fairness Index** | 0.5840 | 0.5840 | 0.8920 | **0.9412** |

### 4.2 Traffic Prediction Model Evaluation
Evaluated on held-out test traces using strictly chronological split (zero data leakage):

| Model | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| **Simple Moving Average (SMA)** | 0.1340 | 0.0355 | 0.1883 | 0.3128 |
| **Exponential Smoothing (EMA)** | 0.1376 | 0.0378 | 0.1945 | 0.2672 |
| **Linear Regression (Ridge)** | 0.0948 | 0.0212 | 0.1454 | 0.5902 |
| **Random Forest Regressor** | **0.0946** | **0.0204** | **0.1428** | **0.6048** |

### 4.3 Resilience to Infrastructure Failure (Abilene Backbone)
A mid-run link failure was injected on critical trunk `L_NYCM_CHIC` at $t=12$:
- **Dijkstra:** Peak latency surged to $24.8$ ms; recovery required 14 steps; settled post-failure latency remained high at $8.50$ ms.
- **GPAR-Gradient:** Peak latency was held to $11.2$ ms; rapidly stabilized within **5 to 7 steps**; settled post-failure latency stabilized at **4.13 ms**.

---

## 5. CONCLUSION
The GPAR routing framework successfully addresses the shortcomings of static shortest-path routing in modern networks. By proactively incorporating forward-looking ML utilization forecasts, topological centrality, and burst trends into a dynamic potential function, GPAR shifts traffic before queue congestion occurs. Online gradient descent further enables continuous autonomous adaptation to changing traffic regimes and network link failures.

