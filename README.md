# AI-Powered Predictive Routing Algorithm for Computer Networks (GPAR)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-green.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-orange.svg)](https://scikit-learn.org/)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.2-yellow.svg)](https://networkx.org/)
[![Tests](https://img.shields.io/badge/Tests-31%20Passed-brightgreen.svg)]()



---

## 1. Project Overview

Modern computer networks frequently suffer from congestion, packet loss, and uneven load distribution under bursty, dynamic, or hotspot workloads. Traditional shortest-path routing algorithms such as **Dijkstra** and **Bellman-Ford** optimize static path metrics (such as propagation delay or hop count) and react only after bottlenecks have already formed.

**GPAR (Gradient-based Potential-Aware Routing)** is a proactive, closed-loop routing framework that assigns every communication link a dynamic potential:

$$\phi(u,v) = \alpha \cdot U + \beta \cdot \hat{U} + \gamma \cdot C + \delta \cdot B$$

Where:
- $U \in [0, 1]$: Current Link Utilization
- $\hat{U} \in [0, 1]$: Predicted Future Link Utilization (via Machine Learning)
- $C \in [0, 1]$: Structural Centrality (Normalized Edge Betweenness)
- $B \in [0, 1]$: Burst Trend Indicator ($\Delta U / \Delta t$ and local variance)
- $\alpha, \beta, \gamma, \delta \ge 0$: Adaptive weights tuned dynamically via **Online Gradient Descent**

Routes are selected by finding the path that minimizes cumulative dynamic potential, steering traffic away from emerging congestion hotspots before queues overflow.

---

## 2. Key Features

- **Event-Driven Computer Network Simulator:**
  - Real M/M/1 queueing delay, finite buffer capacities, non-linear delay curves, and authentic packet loss calculations.
  - Interactive HTML5 Canvas network visualizer with animated packet pulses, router icons, and green/yellow/red/grey link status indicators.
- **5 Supported Network Topologies:**
  1. 4×4 Grid Network (16 Nodes, 24 Links)
  2. Random Erdős–Rényi Network (16 Nodes, guaranteed connected)
  3. Scale-Free Barabási–Albert Network (16 Nodes, power-law degree)
  4. Abilene US Research Backbone (11 Nodes, 14 real intercity links)
  5. GÉANT Pan-European Backbone (22 Nodes, 35 research links)
- **Machine Learning Traffic Prediction:**
  - Compares Simple Moving Average (SMA), Exponential Smoothing (EMA), Linear Regression (Ridge), and Random Forest Regressor.
  - Strict chronological train/test split to guarantee zero temporal data leakage.
  - Full evaluation metrics: MAE, MSE, RMSE, and $R^2$ Score with persistence via `joblib`.
- **Online Gradient Descent Weight Adaptation:**
  - Automatically adapts $[\alpha, \beta, \gamma, \delta]$ in real time to minimize an operational loss function penalizing latency, packet loss, congestion, and traffic unfairness.
- **Fair 4-Way Algorithm Benchmark:**
  - Evaluates Dijkstra, Bellman-Ford, GPAR-Prediction, and GPAR-Gradient under identical traffic traces, random seeds, and hotspot scenarios.
- **Resilience & Link Failure Simulation:**
  - Mid-run link failure injection, dynamic rerouting, recovery time tracking, and link restoration.
- **Professional Web Dashboard (Dark Navy NOC Aesthetic):**
  - 7 Interactive Pages: Overview, Network Simulator, AI Prediction, GPAR Routing, Algorithm Comparison, Failure Simulation, and Analytics Reports.
  - Persistent SQLite storage and CSV export functionality.

---

## 3. Technology Stack

- **Backend:** Python 3, Flask, REST APIs, SQLite3
- **Simulation:** NetworkX, Custom Event-Driven Queueing Engine, SciPy
- **AI / ML:** Scikit-learn, NumPy, Pandas, Joblib
- **Frontend:** HTML5 Canvas, CSS3, JavaScript, Bootstrap 5, Chart.js

---

## 4. Project Structure

```
5th sem aiml/
├── app.py                      # Flask main entry point
├── config.py                   # Configuration and hyperparameter settings
├── requirements.txt            # Python dependencies
├── pytest.ini                  # Pytest configuration
├── README.md                   # This project guide
│
├── simulator/                  # Event-driven network simulation core
│   ├── network.py              # NetworkLink with M/M/1 queueing physics
│   ├── topology.py             # 5 Topologies (Grid, ER, BA, Abilene, GÉANT)
│   ├── traffic_generator.py    # Flows: Constant, Random, Bursty, Hotspot (12 flows)
│   ├── event_engine.py         # Master event engine coordinating simulation ticks
│   └── metrics.py              # Latency, P95, Packet Loss, Jain's Fairness, LP Bound
│
├── algorithms/                 # Routing algorithms
│   ├── dijkstra.py             # Classical Dijkstra baseline
│   ├── bellman_ford.py         # Classical Bellman-Ford baseline
│   ├── potential.py            # Dynamic potential formulation phi(u, v)
│   ├── gpar.py                 # Potential-weighted Dijkstra routing engine
│   └── gradient_optimizer.py   # Online Gradient Descent on weights [alpha, beta, gamma, delta]
│
├── ml/                         # Machine Learning traffic prediction
│   ├── data_preprocessing.py   # Chronological feature extraction (lag, rolling, burst)
│   ├── traffic_prediction.py   # SMA, EMA, Linear Regression, Random Forest
│   ├── train_model.py          # Supervised training pipeline
│   ├── evaluate_model.py       # MAE, MSE, RMSE, R2 evaluation
│   └── saved_models/           # Serialized joblib model weights
│
├── backend/                    # Backend API and persistence
│   ├── routes.py               # REST API endpoints for all pages
│   ├── simulation_manager.py   # Manager coordinating engine and comparisons
│   └── database.py             # SQLite persistence and CSV export
│
├── frontend/                   # UI Dashboard (Dark Navy NOC theme)
│   ├── templates/              # Jinja2 HTML templates (7 pages)
│   │   ├── base.html
│   │   ├── overview.html       # Page 1: Overview KPIs & live telemetry
│   │   ├── simulator.html      # Page 2: Interactive canvas & packet animation
│   │   ├── prediction.html     # Page 3: AI Traffic Prediction & curves
│   │   ├── gpar.html           # Page 4: Dynamic link potentials table & weights
│   │   ├── comparison.html     # Page 5: 4-Way comparative benchmark
│   │   ├── failure.html        # Page 6: Link failure & resilience testing
│   │   └── reports.html        # Page 7: Historical reports & CSV export
│   └── static/
│       ├── css/style.css       # Dark navy enterprise styling
│       └── js/
│           ├── app.js          # Master frontend controller
│           ├── network_canvas.js # Canvas router & packet visualizer
│           └── charts.js       # Chart rendering utilities
│
├── tests/                      # Automated test suite (31 tests)
│   ├── test_topology.py
│   ├── test_simulator.py
│   ├── test_ml.py
│   ├── test_algorithms.py
│   └── test_api.py
│
├── scripts/
│   └── seed_demo_data.py       # Seeds initial models, benchmark, and DB logs
│
└── reports/
    ├── PROJECT_REPORT.md       # Full formal project report
    └── viva_questions_answers.md # Viva-voce defense questions and answers
```

---

## 5. Quickstart & Installation

### Step 1: Clone / Navigate to Project Directory
```bash
cd "predictive-routing"
```

### Step 2: Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Seed Demo Data and Train Models
```bash
python scripts/seed_demo_data.py
```

### Step 5: Start the Application
```bash
python app.py
```
Open your web browser and navigate to:
```
http://127.0.0.1:5001
```

---

## 6. Running Automated Tests

Run the full automated test suite (31 unit and integration tests):
```bash
./venv/bin/pytest -v
```

---

## 7. Viva Defense Summary

For detailed viva preparation and answers to common examiner questions, review:
[`reports/viva_questions_answers.md`](reports/viva_questions_answers.md)

Key talking points for presentation:
1. **Explain the Motivation:** Static Dijkstra causes link saturation under hotspot traffic; GPAR proactively diverts flows before queues fill.
2. **State the Formula Clearly:** $\phi(u,v) = \alpha U + \beta \hat{U} + \gamma C + \delta B$.
3. **Highlight ML Rigor:** Strict chronological train/test split with zero temporal data leakage; Random Forest achieved $R^2 \approx 0.605$ on traffic forecasts.
4. **Resilience Demonstration:** Live failure injection shows GPAR stabilizes in 5–7 steps (settled latency $\sim 4.13$ ms) vs Dijkstra ($8.50$ ms).

