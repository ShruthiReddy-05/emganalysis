import pickle
import joblib

# Fatigue
fatigue_data = pickle.load(open("emg_fatigue_model.pkl", "rb"))
fatigue_model = fatigue_data["model"]
fatigue_scaler = fatigue_data["scaler"]
fatigue_features = fatigue_data["feature_names"]

# Pathology
pathology_model = pickle.load(open("knee_pathology_model.pkl", "rb"))

# Recovery
recovery_pipeline = joblib.load("recovery_pipeline.pkl")