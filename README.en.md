# Forecasting the temperature of a dryer

[Version française](README.md)

Can the temperature of a dryer be forecast several steps ahead from its past measurements and its control inputs? This project compares a neural network, a linear model and two naive baselines on two public datasets, then serves the best model behind an API.

**Main result:** on the laboratory setup, adding the heating voltage to the linear model's inputs raises the R² of the long forecast from -0.06 to 0.98. The neural network does no better. On the industrial dryer, none of the models tested is reliable enough for a long forecast.

![Forecast on the laboratory setup](results/prevision_96-006.png)

The code comments and chart labels are in French.

## Starting point

The project builds on my coursework notebook: a neural network that only saw past temperatures. Its long forecast was poor, with an R² of -2.63 on the industrial dryer and -0.18 on the laboratory setup. A negative R² means the model does worse than the mean of the test period.

I corrected three points:

- **Naive baselines.** Without them, a good one-step score proves nothing: temperature changes little from one measurement to the next.
- **Scaling.** It was computed on the whole series, test included. It is now computed on the training data only.
- **Inputs.** The files also contain the process control inputs, which the notebook ignored.

The code was rewritten with the help of Claude (Anthropic).

## Results

RMSE on the test period (the last 30%), in the unit of the file: lower is better. "Long forecast" means the model starts at the split and runs through the whole test period without seeing a single new measurement.

**Laboratory setup (96-006)**

| Model | 1 step | 10 steps | 30 steps | Long forecast | R², long forecast |
|---|---:|---:|---:|---:|---:|
| Last value | 0.198 | 0.924 | 1.078 | 0.772 | -0.05 |
| Mean | 0.787 | 0.799 | 0.792 | 0.776 | -0.06 |
| Linear | 0.110 | 0.766 | 0.794 | 0.775 | -0.06 |
| MLP | 0.106 | 1.043 | 1.094 | 1.034 | -0.92 |
| Linear + control inputs | 0.040 | 0.080 | 0.098 | 0.098 | 0.98 |
| MLP + control inputs | 0.042 | 0.095 | 0.098 | 0.097 | 0.98 |

**Industrial dryer (96-016)**

| Model | 1 step | 10 steps | 30 steps | Long forecast | R², long forecast |
|---|---:|---:|---:|---:|---:|
| Last value | 0.186 | 1.494 | 2.475 | 3.531 | -1.74 |
| Mean | 7.319 | 7.388 | 7.369 | 7.252 | -10.58 |
| Linear | 0.173 | 1.375 | 2.408 | 3.979 | -2.48 |
| MLP | 0.300 | 3.658 | 4.781 | 2.963 | -1.17 |
| Linear + control inputs | 0.211 | 1.211 | 2.110 | 2.877 | -0.82 |
| MLP + control inputs | 1.872 | 3.986 | 4.390 | 4.527 | -3.60 |

The neural network depends on its initialisation: its scores are the mean of 5 training runs. All standard deviations are in [scores.csv](results/scores.csv).

**Laboratory setup (96-006).** Without the heating voltage, the models fall back to an average value: nothing in past temperatures announces the next change of input. With it, they follow the measurement over all 300 steps.

**Industrial dryer (96-016).** At one step, the linear model with control inputs does worse than "same value as before" (0.211 against 0.186). It becomes the best at 10 and 30 steps, but its R² for the long forecast stays negative (-0.82). A likely explanation is that 46% of the test temperatures exceed the maximum seen during training: the model has to extrapolate.

![Forecast on the industrial dryer](results/prevision_96-016.png)

## Method

1. Chronological split: 70% for training, 30% for testing.
2. The model receives a window of the latest values and predicts the next one. The window size (5, 10 or 20) is chosen on the end of the training data, never on the test data.
3. To forecast further ahead, each prediction is fed back into the window.
4. **Strong assumption:** future control inputs are known. This is realistic for a set point decided in advance. It is less so for the raw material flow of the industrial dryer, which varies constantly.

## Limits

- A single train/test split per dataset, on 867 and 1,000 measurements.
- The network keeps the notebook's architecture (64 and 32 neurons). I did not try to optimise it, so nothing says a better tuned network would also fail.
- Some training runs of the network stop at the 2,000-iteration limit before converging.
- The served model comes from a laboratory setup, not from a production dryer.

## Running the project

Python 3.13.

```bash
pip install -r requirements-dev.txt
python -m sechoir.download    # fetches the data
python -m sechoir.evaluate    # recomputes the scores and figures
python -m sechoir.train       # trains the model served by the API
python -m pytest
```

The API, with or without Docker:

```bash
uvicorn sechoir.api:app
docker build -t sechoir . && docker run -p 8000:8000 sechoir
```

Interactive documentation is at http://localhost:8000/docs. `POST /predict` expects at least 20 past temperatures, the matching control inputs plus the planned ones, and the desired horizon.

On every push, GitHub Actions checks the style, runs the tests, builds the Docker image and checks that the API starts.

## Data

De Moor B.L.R. (ed.), *DaISy: Database for the Identification of Systems*, Department of Electrical Engineering, ESAT/STADIUS, KU Leuven, Belgium, URL: http://homes.esat.kuleuven.be/~smc/daisy/, accessed 22 December 2026. Datasets used:

- *Data from an industrial dryer (supplied by Cambridge Control Ltd)*, section Process Industry Systems, code 96-016. One measurement every 10 seconds.
- *Data of a laboratory setup acting like a hair dryer*, section Mechanical Systems, code 96-006.

DaISy asks to be cited and states no redistribution licence. The files are therefore not copied into this repository.

## Licence

Code in the public domain ([Unlicense](LICENSE)). This does not cover the DaISy data, which is not included.
