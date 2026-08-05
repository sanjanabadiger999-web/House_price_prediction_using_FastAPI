import io
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="California House Price Prediction API",
    version="1.0"
)

# -------------------- Load Model --------------------
model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")

# -------------------- Input Schema --------------------
class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median Income")
    HouseAge: float = Field(ge=0, description="House Age")
    AveRooms: float = Field(gt=0, description="Average Rooms")
    AveBedrms: float = Field(gt=0, description="Average Bedrooms")
    Population: float = Field(gt=0, description="Population")
    AveOccup: float = Field(gt=0, description="Average Occupancy")
    Latitude: float = Field(ge=32, le=42, description="Latitude")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude")


# -------------------- Home --------------------
@app.get("/")
def home():
    return {
        "message": "California House Price Prediction API",
        "status": "Running",
        "endpoints": {
            "Single Prediction": "/predict",
            "CSV Prediction": "/predict-file",
            "Health": "/health"
        }
    }


# -------------------- Health --------------------
@app.get("/health")
def health():
    return {
        "status": "Running",
        "model": "RandomForestRegressor",
        "features": features
    }


# -------------------- Single Prediction --------------------
@app.post("/predict")
def predict(house: HouseFeatures):
    try:

        input_df = pd.DataFrame([{
            "MedInc": house.MedInc,
            "HouseAge": house.HouseAge,
            "AveRooms": house.AveRooms,
            "AveBedrms": house.AveBedrms,
            "Population": house.Population,
            "AveOccup": house.AveOccup,
            "Latitude": house.Latitude,
            "Longitude": house.Longitude
        }])

        input_df = input_df[features]

        prediction = model.predict(input_df)[0]
        price = prediction * 100000

        return {
            "Predicted Price": f"${price:,.0f}",
            "Confidence Range": f"${price-39000:,.0f} to ${price+39000:,.0f}"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# -------------------- CSV Prediction --------------------
@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):

    # Check file extension
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file only."
        )

    # Read uploaded file
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid CSV file."
        )

    # Empty file
    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="CSV file is empty."
        )

    # Required columns
    required_columns = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude"
    ]

    # Check missing columns
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Missing columns: {missing_columns}"
        )

    try:

        # Keep original dataframe
        result_df = df.copy()

        # Prediction
        predictions = model.predict(df[features])

        # Add prediction columns
        result_df["Predicted_Price"] = (predictions * 100000).round(0)

        result_df["Predicted_Price_USD"] = result_df["Predicted_Price"].apply(
            lambda x: f"${x:,.0f}"
        )

        # Convert to CSV
        output = io.StringIO()
        result_df.to_csv(output, index=False)
        output.seek(0)

        return StreamingResponse(
            io.BytesIO(output.getvalue().encode()),
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=predictions.csv"
            }
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )