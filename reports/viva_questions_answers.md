# AI-Powered Predictive Routing Algorithm for Computer Networks (GPAR)
## Comprehensive Viva-Voce Preparation & Defense Guide

**Course:** Artificial Intelligence and Machine Learning (IS353IA) &bull; Lab - Part B  
**Academic Year:** 2026–27  
**Students:** Nikhil Sharma (1RV24IS081), Penumatcha Pavan Varma (1RV24IS089)  
**Algorithm:** GPAR (Gradient-based Potential-Aware Routing)

---

### Q1: What is the primary problem with traditional routing algorithms like Dijkstra and Bellman-Ford in modern high-speed networks?
**Answer:**  
Traditional shortest-path algorithms calculate routes based on static link metrics such as physical propagation delay or hop count. Under dynamic, bursty, or hotspot traffic workloads:
1. They repeatedly route all traffic along the single static shortest path, creating severe bottleneck links and buffer overflow.
2. They are strictly reactive: they only adjust after packet loss and queue buildup have already degraded performance.
3. They fail to exploit underutilized alternative paths across the network, leading to poor Jain’s fairness and high tail (P95) latency.

---

### Q2: How does the GPAR algorithm solve this problem?
**Answer:**  
GPAR (Gradient-based Potential-Aware Routing) introduces a **dynamic multi-signal link potential** $\phi(u,v)$:
$$\phi(u,v) = \alpha U + \beta \hat{U} + \gamma C + \delta B$$
Instead of minimizing static hop distance, GPAR executes potential-weighted Dijkstra routing to find the path with the **minimum cumulative potential**. This proactively diverts traffic away from:
- Links that are currently busy ($U$).
- Links that are **predicted** to become congested in the next time horizon ($\hat{U}$).
- Links with high structural network centrality ($C$) that act as critical topological bridges.
- Links experiencing sudden burst surges ($B$).

---

### Q3: What do the four components $U, \hat{U}, C, B$ represent, and how are they normalized?
**Answer:**
1. **$U \in [0, 1]$ (Current Link Utilization):**
   $$U = \frac{\text{Current Traffic Load (Mbps)}}{\text{Link Capacity (Mbps)}}$$
2. **$\hat{U} \in [0, 1]$ (Predicted Utilization):**
   Forecasted utilization for time $t+1$ produced by the Machine Learning module (Random Forest Regressor / Linear Regression).
3. **$C \in [0, 1]$ (Structural Centrality):**
   Normalized edge betweenness centrality:
   $$C_B(e) = \sum_{s \neq t} \frac{\sigma_{st}(e)}{\sigma_{st}}$$
   Identifies links that carry a disproportionate number of shortest paths. High $C$ links are protected from being saturated.
4. **$B \in [0, 1]$ (Burst Trend):**
   Rate of change (first difference gradient) and local volatility:
   $$B = \min\left(1.0, \max\left(0.0, \frac{\Delta U}{\Delta t} + 2\sigma_U\right)\right)$$
   Spikes immediately when traffic surges occur, before queues overflow.

---

### Q4: How does GPAR calculate edge weights for path computation?
**Answer:**  
Edge costs are computed as:
$$w_{\text{GPAR}}(u, v) = \text{base\_latency}(u, v) \cdot [1.0 + \kappa \cdot \phi(u, v)]$$
where $\kappa$ is the penalty multiplier (set to $4.0$).
- When $\phi \to 0$ (idle link), cost equals base propagation latency.
- When $\phi \to 1$ (heavily loaded, predicted surge, critical bridge), cost multiplies $5\times$, prompting Dijkstra to select an alternative detour path.
- If a link fails, $w_{\text{GPAR}} = \infty$, cleanly eliminating it from the routing graph.

---

### Q5: What is the difference between GPAR-Prediction and GPAR-Gradient?
**Answer:**
- **GPAR-Prediction:** Uses the multi-signal potential formula with fixed, balanced weights ($\alpha=0.35, \beta=0.35, \gamma=0.15, \delta=0.15$). It incorporates forward-looking ML forecasts, avoiding reactive congestion.
- **GPAR-Gradient:** Additionally implements an **Online Gradient Descent Optimizer**. After observing actual end-to-end network latency, packet loss, congestion ratio, and fairness deficit at each time step, it updates $[\alpha, \beta, \gamma, \delta]$ dynamically to adapt to changing network regimes.

---

### Q6: What is the loss function used in Online Gradient Descent?
**Answer:**  
The operational network loss function penalizes four core performance metrics:
$$\mathcal{L}(\mathbf{w}) = w_{\text{lat}} \cdot \frac{\bar{L}}{L_0} + w_{\text{loss}} \cdot P_{\text{loss}} + w_{\text{cong}} \cdot \text{CongestionRatio} + w_{\text{fair}} \cdot (1 - \text{JainFairness})$$
where:
- $\bar{L}$: mean network latency (normalized by $L_0 = 35.0$ ms)
- $P_{\text{loss}}$: end-to-end packet loss ratio
- $\text{CongestionRatio}$: percentage of links with $U \ge 75\%$
- $1 - \text{JainFairness}$: unfairness penalty
- Weights are projected onto the probability simplex: $\sum w_i = 1.0$ and $w_i \in [0.05, 0.70]$.

---

### Q7: How did you prevent data leakage in the ML Traffic Prediction module?
**Answer:**  
We enforced strict **chronological train/test separation**:
1. Traces are ordered temporally.
2. The model is trained exclusively on early time slices ($t \in [0, T_{\text{train}}]$).
3. The model is evaluated on subsequent time slices ($t \in [T_{\text{train}}, T_{\text{end}}]$).
4. No future information or test labels are used in moving window calculations or feature scaling.

---

### Q8: What ML models were evaluated, and how did they compare?
**Answer:**  
We evaluated four models:
1. **Simple Moving Average (SMA):** MAE $\approx 0.1340$, $R^2 \approx 0.3128$
2. **Exponential Smoothing (EMA):** MAE $\approx 0.1376$, $R^2 \approx 0.2672$
3. **Linear Regression (Ridge):** MAE $\approx 0.0948$, $R^2 \approx 0.5902$
4. **Random Forest Regressor:** MAE $\approx 0.0946$, $R^2 \approx 0.6048$

The supervised regressors (Random Forest and Ridge) outperformed moving averages by over $28\%$ in MAE because they leverage multi-lag autoregressive features and burst trend slopes.

---

### Q9: How does the network simulator model queueing and packet loss?
**Answer:**  
The custom simulator implements finite-buffer M/M/1 queueing dynamics:
- **Delay:** Total latency is the sum of propagation delay, transmission delay ($L/C$), and non-linear queueing delay:
  $$d_{\text{queue}} = \frac{U}{1 - U} \cdot d_{\text{trans}} + \frac{Q_{\text{occupancy}}}{C}$$
- **Buffer & Loss:** Links have finite buffer capacity (e.g. $10$ Mbits). When incoming load exceeds capacity and buffer fills, excess packets are dropped, computing an authentic packet loss ratio $P_{\text{loss}}$.

---

### Q10: How does GPAR handle mid-run link failures?
**Answer:**  
When an active link fails:
1. Its operational status is set to `failed` and its edge weight becomes $\infty$.
2. The dynamic potential calculator immediately updates topological centrality on the active subgraph.
3. Potential-weighted Dijkstra instantly detects the failure and re-routes active flows onto alternative paths.
4. In our benchmark experiments on the Abilene backbone, GPAR stabilized within **5 to 7 time steps** with settled latency of $\sim 4.13$ ms, whereas Dijkstra suffered severe packet loss and higher post-failure latency of $\sim 8.50$ ms.

