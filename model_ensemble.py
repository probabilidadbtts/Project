import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
import xgboost as xgb
import tensorflow as tf

def build_lstm(input_shape):
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, return_sequences=True, input_shape=input_shape),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(3, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model

def train_ensemble(df):
    X = df.drop(columns=["btts_yes", "team_goals", "corners"])
    y = df[["btts_yes", "team_goals", "corners"]]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    cat = CatBoostClassifier(verbose=0)
    cat.fit(X_train, y_train["btts_yes"])

    xgb_model = xgb.XGBClassifier()
    xgb_model.fit(X_train, y_train["team_goals"])

    lstm_input = np.expand_dims(X_train.values, axis=1)
    lstm = build_lstm((1, X_train.shape[1]))
    lstm.fit(lstm_input, y_train.values, epochs=5, batch_size=32, verbose=0)

    return cat, xgb_model, lstm

def predict_ensemble(models, df):
    cat, xgb_model, lstm = models
    lstm_input = np.expand_dims(df.values, axis=1)

    p1 = cat.predict_proba(df)[:,1]
    p2 = xgb_model.predict_proba(df)[:,1]
    p3 = lstm.predict(lstm_input)[:,0]

    final = (p1 + p2 + p3) / 3
    return final
