"""API de prévision : uvicorn sechoir.api:app"""

import os
from functools import lru_cache

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

from sechoir.model import forecast
from sechoir.train import MODEL_PATH

app = FastAPI(title="Prévision de température d'un séchoir")


class Request(BaseModel):
    temperatures: list[FiniteFloat] = Field(description="Dernières mesures, de la plus ancienne "
                                                        "à la plus récente")
    commandes: list[list[FiniteFloat]] = Field(
        description="Une ligne par pas : le passé, puis les consignes prévues jusqu'à "
                    "l'avant-dernier pas de l'horizon")
    horizon: int = Field(ge=1, le=100)


@lru_cache
def saved_model():
    return joblib.load(os.environ.get("MODEL_PATH", MODEL_PATH))


@app.get("/health")
def health():
    return {"status": "ok", "fenetre": saved_model()["model"].lookback}


@app.post("/predict")
def predict(request: Request):
    saved = saved_model()
    model, n_inputs = saved["model"], saved["n_inputs"]
    n_past = len(request.temperatures)
    if n_past < model.lookback:
        raise HTTPException(422, f"Il faut au moins {model.lookback} températures")
    n_rows = n_past + request.horizon - 1
    if len(request.commandes) != n_rows or any(len(r) != n_inputs for r in request.commandes):
        raise HTTPException(422, f"Il faut {n_rows} lignes de {n_inputs} commandes")
    predicted = forecast(model, np.array(request.temperatures), np.array(request.commandes),
                         [n_past], request.horizon)[0]
    return {"temperatures_prevues": [round(float(v), 3) for v in predicted]}
