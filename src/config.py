from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "pricing_data.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "modeling_data.csv"
MODEL_PATH = BASE_DIR / "outputs" / "models" / "demand_model.joblib"
FEATURES_PATH = BASE_DIR / "outputs" / "models" / "feature_columns.json"
ELASTICITY_PATH = BASE_DIR / "outputs" / "results" / "elasticity_summary.csv"
OPTIMIZATION_PATH = BASE_DIR / "outputs" / "results" / "pricing_optimization_results.csv"
SIMULATION_PATH = BASE_DIR / "outputs" / "results" / "scenario_simulation_sample.csv"
METRICS_PATH = BASE_DIR / "outputs" / "results" / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "outputs" / "figures" / "feature_importance.png"
OPTIMIZATION_FIGURE_PATH = BASE_DIR / "outputs" / "figures" / "optimization_curve.png"
DEMAND_CURVE_PATH = BASE_DIR / "outputs" / "figures" / "demand_curve_example.png"
