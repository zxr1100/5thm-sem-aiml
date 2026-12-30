import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Ensure matplotlib uses a writable temporary directory in sandbox/production
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "gpar-predictive-routing-vtu-2026-secret-key")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    PORT = int(os.environ.get("PORT", 5001))
    HOST = os.environ.get("HOST", "127.0.0.1")

    # Storage Paths
    DATA_DIR = BASE_DIR / "data"
    DB_PATH = DATA_DIR / "gpar_database.sqlite"
    MODELS_DIR = BASE_DIR / "ml" / "saved_models"
    REPORTS_DIR = BASE_DIR / "reports"
    TRAFFIC_DIR = DATA_DIR / "traffic"

    # Simulation Default Parameters
    DEFAULT_LINK_CAPACITY = 100.0   # Mbps
    DEFAULT_BUFFER_CAPACITY = 50.0  # Mbits (queue capacity before dropping)
    PACKET_SIZE_BITS = 12000        # 1500 bytes standard MTU
    SIM_TIME_STEP_MS = 100          # 100ms discrete tick
    CONGESTION_THRESHOLD = 0.75     # Utilization > 75% considered congested

    # GPAR Default Weights: alpha*U + beta*U_hat + gamma*C + delta*B
    GPAR_DEFAULT_ALPHA = 0.35       # Current utilization weight
    GPAR_DEFAULT_BETA = 0.35        # Predicted utilization weight
    GPAR_DEFAULT_GAMMA = 0.15       # Structural centrality weight
    GPAR_DEFAULT_DELTA = 0.15       # Burst trend weight
    GPAR_KAPPA = 4.0                # Potential penalty multiplier for edge cost

    # Online Gradient Descent Parameters
    GRADIENT_LEARNING_RATE = 0.04
    MIN_WEIGHT = 0.05
    MAX_WEIGHT = 0.75

    # Hotspot Benchmark Scenario (from Synopsis)
    HOTSPOT_CONCURRENT_FLOWS = 12
    HOTSPOT_FLOW_RATE_MBPS = 60.0

