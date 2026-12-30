"""
Seed initial demo data, pre-trained ML models, and historical simulation runs
so the application is fully populated with rich data on first launch.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.simulation_manager import sim_manager
from ml.train_model import train_and_evaluate_all_models


def seed_all():
    print("1. Training and persisting initial Machine Learning models...")
    train_and_evaluate_all_models(save_to_disk=True)

    print("2. Generating initial simulation history across topologies...")
    topologies = ["grid_4x4", "abilene", "geant"]
    algorithms = ["gpar_gradient", "gpar_prediction", "dijkstra"]

    for topo in topologies:
        for algo in algorithms:
            print(f" -> Seeding {topo} with {algo}...")
            sim_manager.reset_session(topology_name=topo, algorithm=algo)
            # Run 25 steps to populate metrics
            for _ in range(25):
                sim_manager.step()
            sim_manager._flush_session_to_db()

    print("3. Pre-running automated benchmark comparison...")
    sim_manager.run_benchmark_comparison(topology_name="grid_4x4", scenario_type="hotspot", steps=30, random_seed=42)

    print("Seeding completed successfully! Database and models ready.")


if __name__ == "__main__":
    seed_all()

