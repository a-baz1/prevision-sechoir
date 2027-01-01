"""Tests sur un procédé simulé : ils tournent sans télécharger les données."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sechoir import api
from sechoir.model import Persistence, forecast, linear, windows
from sechoir.train import train


@pytest.fixture
def process():
    """Procédé du premier ordre piloté par une commande : y[t] = 0.9 y[t-1] + 0.5 u[t-1]."""
    rng = np.random.default_rng(0)
    u = rng.choice([0.0, 1.0], size=(600, 1))
    y = np.zeros(600)
    for t in range(1, 600):
        y[t] = 0.9 * y[t - 1] + 0.5 * u[t - 1, 0]
    return y, u


def test_window_never_contains_the_target():
    y = np.arange(10.0)
    assert windows(y, [5], lookback=3).tolist() == [[2, 3, 4]]


def test_forecast_never_reads_future_temperatures(process):
    y, u = process
    model = linear(5, use_inputs=True).fit(y[:400], u[:400])
    hidden = y.copy()
    hidden[400:] = np.nan
    np.testing.assert_allclose(forecast(model, hidden, u, [400], 50),
                               forecast(model, y, u, [400], 50))


def test_persistence_repeats_last_value(process):
    y, u = process
    assert np.all(forecast(Persistence(), y, u, [100], 5) == y[99])


def test_inputs_make_long_forecast_possible(process):
    y, u = process
    truth = y[400:]
    errors = {}
    for use_inputs in (False, True):
        model = linear(5, use_inputs).fit(y[:400], u[:400])
        errors[use_inputs] = np.abs(forecast(model, y, u, [400], 200)[0] - truth).mean()
    assert errors[True] < 0.1 * errors[False]


@pytest.fixture
def client(process, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    train(*process, path=path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    api.saved_model.cache_clear()
    yield TestClient(api.app)
    api.saved_model.cache_clear()


def test_api_predicts(client, process):
    y, u = process
    body = {"temperatures": y[450:480].tolist(), "commandes": u[450:489].tolist(), "horizon": 10}
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    np.testing.assert_allclose(response.json()["temperatures_prevues"], y[480:490], atol=0.1)


def test_api_rejects_bad_input(client):
    too_short = {"temperatures": [1.0], "commandes": [[0.0]], "horizon": 1}
    assert client.post("/predict", json=too_short).status_code == 422
    missing_inputs = {"temperatures": [1.0] * 30, "commandes": [[0.0]] * 30, "horizon": 5}
    assert client.post("/predict", json=missing_inputs).status_code == 422
