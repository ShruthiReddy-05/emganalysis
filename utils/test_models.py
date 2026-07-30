import pickle
import joblib
import numpy as np
import warnings
from scipy import signal
from scipy.stats import kurtosis, skew
warnings.filterwarnings("ignore")


def extract_features(signal):
    return [np.mean(signal), np.std(signal), np.max(signal), np.min(signal)]


class RecoveryPipeline:
    def __init__(self, model):
        self.model = model
    def predict(self, raw_window_3ch):
        feats = []
        for ch in ["emg1","emg2","emg3"]:
            feats.extend(extract_features(raw_window_3ch[ch]))
        feats = np.array(feats).reshape(1, -1)
        return self.model.predict(feats)[0]

print("\nLoading models...")

fatigue_data = pickle.load(open("emg_fatigue_model.pkl", "rb"))
fatigue_model = fatigue_data["model"]
fatigue_scaler = fatigue_data["scaler"]
fatigue_features = fatigue_data["feature_names"]
print("Fatigue model loaded")

pathology_model = pickle.load(open("knee_pathology_model.pkl", "rb"))
print("Pathology model loaded")

recovery_pipeline = joblib.load("recovery_pipeline.pkl")
print("Recovery model loaded")



print("\nTesting fatigue model")
sample_features = np.random.rand(len(fatigue_features)).reshape(1, -1)
try:
    scaled_features = fatigue_scaler.transform(sample_features)
    pred = fatigue_model.predict(scaled_features)
    print("Fatigue prediction:", pred)
except Exception as e:
    print("Fatigue model error:", e)


print("\nTesting pathology model")
pathology_features = np.random.rand(38).reshape(1, -1)
try:
    pred = pathology_model.predict(pathology_features)
    print("Pathology prediction:", pred)
except Exception as e:
    print("Pathology model error:", e)

print("\nTesting recovery model")
print(type(recovery_pipeline))
# Needed for pickle reconstruction
FS = 1000
WINDOW = 256
STEP = 128
def extract_features(signal_window):
    feats = []
    # ---- Time domain ----
    rms = np.sqrt(np.mean(signal_window**2))
    mav = np.mean(np.abs(signal_window))
    var = np.var(signal_window)
    wl = np.sum(np.abs(np.diff(signal_window)))
    zc = np.sum(np.diff(np.sign(signal_window)) != 0)
    ssc = np.sum(np.diff(np.sign(np.diff(signal_window))) != 0)
    kur = kurtosis(signal_window)
    skw = skew(signal_window)
    peak = np.max(np.abs(signal_window))
    p75 = np.percentile(signal_window, 75)
    feats.extend([rms, mav, var, wl, zc, ssc, kur, skw, peak, p75])
    # ---- Frequency domain (Welch) ----
    freqs, psd = signal.welch(signal_window, fs=FS, nperseg=128)
    total_power = np.sum(psd)
    bands = [(0,20),(20,50),(50,100),(100,200),(200,400)]
    for low, high in bands:
        idx = np.logical_and(freqs>=low, freqs<high)
        feats.append(np.sum(psd[idx]))
    if total_power == 0:
        feats.extend([0,0])
    else:
        cumulative = np.cumsum(psd)
        mdf = freqs[np.where(cumulative >= total_power/2)[0][0]]
        centroid = np.sum(freqs * psd) / total_power
        feats.extend([mdf, centroid])

    return feats

class RecoveryPipeline:
    def __init__(self, model):
        self.model = model
    def predict(self, raw_window_3ch):
        feats = []
        for ch in ["emg1","emg2","emg3"]:
            feats.extend(extract_features(raw_window_3ch[ch]))
        feats = np.array(feats).reshape(1, -1)
        return self.model.predict(feats)[0]

# Create fake EMG window
WINDOW = 256 
sample_input = {
    "emg1": np.random.randn(WINDOW),
    "emg2": np.random.randn(WINDOW),
    "emg3": np.random.randn(WINDOW)
}
print("\nTesting recovery model")
try:
    pred = recovery_pipeline.predict(sample_input)
    print("Recovery prediction:", pred)

except Exception as e:
    print("Recovery model error:", e)