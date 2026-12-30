"""
Flask Web Application for GPAR: AI-Powered Predictive Routing Algorithm for Computer Networks.
Main entry point coordinating Backend APIs, Simulation Engine, ML models, and Frontend Dashboard.
"""

import os
import sys
from pathlib import Path
from flask import Flask, render_template, redirect, url_for, send_from_directory

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure writable matplotlib cache dir
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

from config import Config
from backend.routes import api_bp
from backend.simulation_manager import sim_manager


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "frontend" / "templates"),
        static_folder=str(PROJECT_ROOT / "frontend" / "static")
    )
    app.config.from_object(Config)

    # Register API blueprint
    app.register_blueprint(api_bp)

    # UI Page Routes
    @app.route("/")
    def index():
        return render_template("overview.html", page="overview")

    @app.route("/overview")
    def page_overview():
        return render_template("overview.html", page="overview")

    @app.route("/simulator")
    def page_simulator():
        return render_template("simulator.html", page="simulator")

    @app.route("/live-lab")
    def page_live_lab():
        return render_template("live_lab.html", page="live_lab")

    @app.route("/prediction")
    def page_prediction():
        return render_template("prediction.html", page="prediction")

    @app.route("/gpar")
    def page_gpar():
        return render_template("gpar.html", page="gpar")

    @app.route("/digital-twin")
    def page_digital_twin():
        return render_template("digital_twin.html", page="digital_twin")

    @app.route("/architecture")
    def page_architecture():
        return render_template("architecture.html", page="architecture")

    @app.route("/comparison")
    def page_comparison():
        return render_template("comparison.html", page="comparison")

    @app.route("/failure")
    def page_failure():
        return render_template("failure.html", page="failure")

    @app.route("/reports")
    def page_reports():
        return render_template("reports.html", page="reports")

    return app


app = create_app()

if __name__ == "__main__":
    print(f"============================================================")
    print(f"  GPAR: AI-POWERED PREDICTIVE ROUTING FOR COMPUTER NETWORKS ")
    print(f"  Starting Server at http://{Config.HOST}:{Config.PORT}")
    print(f"============================================================")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)

