import json
import pickle
import joblib
import numpy as np
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama
from scipy import signal
from scipy.stats import kurtosis, skew
import warnings
warnings.filterwarnings("ignore")


llm = Ollama(model="llama3.1:8b")


#This is the feature from Sharvari code from recovery_pipeline.ipynb
FS = 1000
def extract_features(signal_window):
    feats = []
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

#This is class from Sharvari code from recovery_pipeline.ipynb
class RecoveryPipeline:
    def __init__(self, model):
        self.model = model
    def predict(self, raw_window_3ch):
        feats = []
        for ch in ["emg1","emg2","emg3"]:
            feats.extend(extract_features(raw_window_3ch[ch]))
        feats = np.array(feats).reshape(1, -1)
        return self.model.predict(feats)[0]



#Load the models from the .pkl files.
fatigue_data = pickle.load(open(r"models\emg_fatigue_model.pkl", "rb"))
fatigue_model = fatigue_data["model"]
fatigue_scaler = fatigue_data["scaler"]
fatigue_features = fatigue_data["feature_names"]
pathology_model = pickle.load(open(r"models\knee_pathology_model.pkl", "rb"))
recovery_pipeline = joblib.load(r"models\recovery_pipeline.pkl")
print("All models loaded successfully")


# This is internal state of graph, its the data-exch format btw nodes.
class GraphState(TypedDict):
    user_query: str
    emg_data: List[float]
    models_to_run: List[str]
    fatigue_result: str
    pathology_result: str
    recovery_result: str
    final_report: str



# Yaha se Nodes creation starting. See the pipeline_graph sent on wa & in this dir only
def router_node(state: GraphState):
    query = state["user_query"]
    prompt = f"""
You are a medical AI router.

Available models:
fatigue → muscle fatigue detection
pathology → abnormal knee detection
recovery → rehabilitation stage

User query:
{query}

Return ONLY JSON list AFTER EVALUATING the query. The list should contain the models to run based on the query.
Only answer with the model names, no explanations.

Example:
["fatigue","pathology"]
"""
    response = llm.invoke(prompt)
    try:
        models = json.loads(response)
    except:
        print("LLM response parsing error, defaulting to fatigue model")
        models = ["fatigue"]
    print("Router decision:", models)
    return {"models_to_run": models}


def fatigue_node(state: GraphState):
    try:
        features = np.array(state["emg_data"][:len(fatigue_features)]).reshape(1, -1)
        scaled = fatigue_scaler.transform(features)
        prediction = fatigue_model.predict(scaled)[0]
        result = "Fatigued" if prediction == 1 else "Not Fatigued"
    except Exception as e:
        result = f"Fatigue model error: {e}"
    return {"fatigue_result": result}



def pathology_node(state: GraphState):
    try:
        features = np.array(state["emg_data"][:38]).reshape(1, -1)
        prediction = pathology_model.predict(features)[0]
        result = "Abnormal Knee Detected" if prediction == 1 else "Normal Knee"
    except Exception as e:
        result = f"Pathology model error: {e}"
    return {"pathology_result": result}


def recovery_node(state: GraphState):
    try:
        window = 256
        raw_data = {
            "emg1": np.random.randn(window),
            "emg2": np.random.randn(window),
            "emg3": np.random.randn(window)
        }
        prediction = recovery_pipeline.predict(raw_data)
        result = f"Recovery Stage: {prediction}"
    except Exception as e:
        result = f"Recovery model error: {e}"
    return {"recovery_result": result}


def aggregation_node(state: GraphState):
    fatigue = state.get("fatigue_result", "Not evaluated")
    pathology = state.get("pathology_result", "Not evaluated")
    recovery = state.get("recovery_result", "Not evaluated")
    report = f"""
EMG Analysis Results

Fatigue Status: {fatigue}
Knee Pathology: {pathology}
Recovery Stage: {recovery}
"""
    return {"final_report": report}


def recommendation_node(state: GraphState):
    report = state["final_report"]
    prompt = f"""
You are a sports medicine assistant.

Based on the EMG results:

{report}

Provide:
1. Interpretation
2. Risk level
3. Recommendation
Do not give any unnecessary explanation on the results, just a concise recommendation based on the report.
If a particular model was not evaluated, ignore that aspect in your recommendation.
"""
    response = llm.invoke(prompt)
    final = report + "\n\nAI Recommendation:\n" + response
    return {"final_report": final}


def route_models(state: GraphState):
    return state["models_to_run"]

# Actually making the graph and adding nodes and edges.
workflow = StateGraph(GraphState)
workflow.add_node("router", router_node)
workflow.add_node("fatigue", fatigue_node)
workflow.add_node("pathology", pathology_node)
workflow.add_node("recovery", recovery_node)
workflow.add_node("aggregate", aggregation_node)
workflow.add_node("recommend", recommendation_node)
workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    route_models,
    {
        "fatigue": "fatigue",
        "pathology": "pathology",
        "recovery": "recovery",
    },
)
workflow.add_edge("fatigue", "aggregate")
workflow.add_edge("pathology", "aggregate")
workflow.add_edge("recovery", "aggregate")
workflow.add_edge("aggregate", "recommend")
workflow.add_edge("recommend", END)
graph = workflow.compile()

# Testing purposes.
input_state1 = {
    "user_query": "Check my muscle PATHOLOGY and RECOVERY",
    "emg_data": np.random.rand(60).tolist()
}

input_state2={
    "user_query": "I want to know about my muscle FATIGUE",
    "emg_data": np.random.rand(288).tolist()
}
#print(input_state)
result = graph.invoke(input_state1)
print(result["final_report"])
