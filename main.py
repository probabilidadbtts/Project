import os
import pandas as pd
from dotenv import load_dotenv
from data_pipeline import load_daily_matches, load_historical_data, load_contextual_data
from model_ensemble import train_ensemble, predict_ensemble
from utils import filter_predictions, save_predictions

load_dotenv()
API_KEY = os.getenv("THESTATSAPI_KEY")

def adjust_with_context(df, context):
    # Ajuste simple: penalizar ofensiva si hay bajas ofensivas
    for c in context:
        if "injuries" in c:
            for inj in c["injuries"]:
                if inj["type"] == "offensive":
                    df["attack_strength"] *= 0.9
    return df

def main():
    matches = load_daily_matches(API_KEY)
    historical = load_historical_data(API_KEY, league_ids=[1,2,3,4,5])
    context = load_contextual_data(API_KEY, matches["id"].tolist())

    historical = adjust_with_context(historical, context)

    models = train_ensemble(historical)

    preds = predict_ensemble(models, matches.drop(columns=["id"]))
    matches["probabilidad"] = preds

    final = filter_predictions(matches)
    save_predictions(final)

if __name__ == "__main__":
    main()
