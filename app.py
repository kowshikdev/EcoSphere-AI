from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import shap
from math import radians, cos, sin, asin, sqrt
import geopandas as gpd
from shapely.geometry import Point
from groq import Groq
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ecosphere")

# === Load ML model ===
model = joblib.load('climate_safe_housing_model.pkl')

# === Load safe zones data ===
safe_data = pd.read_csv('safe_zones.csv')

# === Load ocean polygons (Natural Earth shapefile) ===
oceans = gpd.read_file("Ne_10m_data/ne_10m_ocean.shp")

# === SHAP explainer ===
# Background is a sample of the real training distribution (safe_zones.csv
# carries the 'occurrence' feature the model was actually fit on), not
# synthetic zeros -- that's what LinearExplainer needs to attribute each
# prediction against.
_shap_background = safe_data[['latitude', 'longitude', 'occurrence']].sample(
    n=min(100, len(safe_data)), random_state=0
)
explainer = shap.LinearExplainer(model, _shap_background)

# === FastAPI setup ===
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # Wildcard origin + credentials is both invalid (browsers reject it) and
    # unneeded -- this API carries no auth/cookies.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Request models ===
class LocationRequest(BaseModel):
    latitude: float
    longitude: float
    flood_weight: float = 0.4
    heat_weight: float = 0.3
    drought_weight: float = 0.3

class ChatRequest(BaseModel):
    message: str

# === Haversine formula ===
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return R * c

# === Ocean detection ===
def is_point_in_ocean(lat, lon):
    point = Point(lon, lat)
    return oceans.contains(point).any()

# === Climate risk generator ===
def get_risks_for_location(lat, lon):
    flood = round(((abs(lat) * 0.73 + abs(lon) * 0.21) % 1), 2)
    heat = round(((abs(lat) * 0.31 + abs(lon) * 0.47) % 1), 2)
    drought = round(((abs(lat) * 0.13 + abs(lon) * 0.59) % 1), 2)
    return flood, heat, drought

# === Main prediction route ===
@app.post("/predict")
def predict(location: LocationRequest):
    if is_point_in_ocean(location.latitude, location.longitude):
        return {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "housing_recommendation": "Location is in ocean/waterbody! 🌊",
            "nearest_safe_locations": [],
            "ocean": True,
            "confidence": 0.0,
            "flood_risk": None,
            "heat_risk": None,
            "drought_risk": None,
            "cri": None,
            "flood_weight": location.flood_weight,
            "heat_weight": location.heat_weight,
            "drought_weight": location.drought_weight,
            "explanation": None,
        }

    flood_val, heat_val, drought_val = get_risks_for_location(location.latitude, location.longitude)

    cri = (
        location.flood_weight * flood_val +
        location.heat_weight * heat_val +
        location.drought_weight * drought_val
    )

    input_data = pd.DataFrame({
        'latitude': [location.latitude],
        'longitude': [location.longitude],
        'occurrence': [cri]
    })

    prediction = model.predict(input_data)[0]

    shap_row = explainer.shap_values(input_data)[0]
    explanation = {
        "base_value": round(float(explainer.expected_value), 4),
        "contributions": {
            "latitude": round(float(shap_row[0]), 4),
            "longitude": round(float(shap_row[1]), 4),
            "occurrence": round(float(shap_row[2]), 4),
        },
    }

    if prediction == 1:
        result = "Safe for Housing ✅"
        nearby_safe = []
    else:
        result = "Risky Zone ❌"
        safe_data['distance_km'] = safe_data.apply(lambda row: haversine(
            location.latitude, location.longitude, row['latitude'], row['longitude']), axis=1)
        nearest = safe_data.sort_values('distance_km').head(3)
        nearby_safe = nearest[['latitude', 'longitude', 'distance_km']].to_dict(orient='records')

    return {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "flood_weight": location.flood_weight,
        "heat_weight": location.heat_weight,
        "drought_weight": location.drought_weight,
        "flood_risk": flood_val,
        "heat_risk": heat_val,
        "drought_risk": drought_val,
        "cri": cri,
        "housing_recommendation": result,
        "nearest_safe_locations": nearby_safe,
        "ocean": False,
        "confidence": 1.0 if prediction == 1 else 0.85,
        "explanation": explanation,
    }


# === Chat integration -- Groq, OpenAI-compatible endpoint ===
# Client is built lazily off an env var rather than at import time: the app
# must boot and /predict must work even when no key is configured.
_groq_api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=_groq_api_key) if _groq_api_key else None
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "llama-3.3-70b-versatile")

def chat_with_groq(message: str) -> str:
    if groq_client is None:
        raise RuntimeError("GROQ_API_KEY not set")
    completion = groq_client.chat.completions.create(
        model=GROQ_CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful, explainable AI assistant for climate housing safety. Always explain your reasoning."},
            {"role": "user", "content": message},
        ],
        temperature=0.7,
    )
    return completion.choices[0].message.content


# === Chat endpoint ===
@app.post("/chat")
def chat(req: ChatRequest):
    try:
        reply = chat_with_groq(req.message)
        return {"reply": reply}
    except Exception as e:
        logger.error(f"Groq chat error: {e}")
        return {"reply": "Sorry, something went wrong while generating a response."}
