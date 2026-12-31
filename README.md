# Household Power Consumption Forecasting with Word2Vec

Forecasts next-day household electricity use (kWh) and groups days into usage patterns. Each hour is turned into a "word" and each day into a "sentence", so Word2Vec can learn a representation of daily behaviour.

## Dataset
[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption): about 2 million minute-level readings from December 2006 to November 2010.

The dataset is not included in this repository because of its size. Download it and place `household_power_consumption.txt` in the project folder.

## Method
1. Average minute readings into hours, dropping incomplete hours and days.
2. Code each hour by total power level and active sub-meters.
3. Train Word2Vec (32 dimensions) and average the word vectors for each day.
4. Cluster days with KMeans, choosing k by silhouette score.
5. Forecast next-day kWh from the past 7 days with a neural network tuned by Optuna.

The data is split by date: 70% training, 15% validation, 15% test.

## Results
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Neural network | | | |
| Ridge regression | | | |
| Yesterday's value | | | |
| 7-day average | | | |

Number of clusters:

## Project Files
- `Power_Consumption_Word2Vec.ipynb`: preprocessing, training and evaluation
- `app.py`: Streamlit app
- `README.md`: project description

## How to Run
The commands below are for Windows Command Prompt with Python 3.12.

```bat
py -3.12 -m venv venv
venv\Scripts\activate
pip install "numpy<2.4" pandas matplotlib scikit-learn gensim optuna tensorflow streamlit notebook
jupyter notebook Power_Consumption_Word2Vec.ipynb
```

In the notebook, set `FILE` to the location of your dataset, then run all cells. This saves the model files and sample inputs next to the dataset.

```bat
streamlit run app.py
```

## Limitations
- Coding readings as words loses numeric detail.
- The data comes from a single household.
- Weather and holidays are not used.


app : https://electricity-consumption-forecasting-lmtrve5zjwtzdfdafp35wy.streamlit.app/
