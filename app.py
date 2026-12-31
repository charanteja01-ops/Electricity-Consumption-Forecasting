import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Household Power Forecast", page_icon="⚡", layout="centered")
BASE_DIR = Path(__file__).resolve().parent
COLS = ["Global_active_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
FILES = ["power_model.keras", "scaler.pkl", "embedding_lookup.pkl", "kmeans.pkl", "meta.pkl"]


@st.cache_resource
def load_artifacts():
    missing = [f for f in FILES if not (BASE_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing file(s) in {BASE_DIR}: {', '.join(missing)}")
    model = tf.keras.models.load_model(BASE_DIR / FILES[0])
    objs = []
    for name in FILES[1:]:
        with open(BASE_DIR / name, "rb") as f:
            objs.append(pickle.load(f))
    return (model, *objs)


try:
    model, scaler, embedding_lookup, kmeans, meta = load_artifacts()
except Exception as e:
    st.error(f"Failed to load model artifacts: {e}")
    st.stop()


def read_data(source) -> pd.DataFrame:
    """Accepts the raw UCI format (';', Date, Time) or a CSV with a 'datetime' column."""
    df = pd.read_csv(source, sep=None, engine="python", na_values="?")
    if {"Date", "Time"} <= set(df.columns):
        df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    else:
        df.index = pd.to_datetime(df["datetime"])
    return df[COLS].astype(float).sort_index()


def preprocess(df):
    """Same steps as the notebook: minutes -> hours -> words -> day vectors."""
    g = df.resample("h")
    hourly = g.mean()[g.count().min(axis=1) >= 45]
    level = np.searchsorted(meta["edges"], hourly[COLS[0]].values)
    on = [(hourly[c].values > 1).astype(int) for c in COLS[1:]]
    words = pd.Series([f"p{p}_k{a}_l{b}_h{c}" for p, a, b, c in zip(level, *on)], index=hourly.index)

    by_day = hourly.groupby(hourly.index.normalize())
    days = by_day.size()[lambda s: s >= 20].index
    kwh = by_day[COLS[0]].mean().loc[days] * 24
    sentences = {d: words[words.index.normalize() == d].tolist() for d in days}
    vectors = []
    for d in days:
        v = [embedding_lookup[w] for w in sentences[d] if w in embedding_lookup]
        vectors.append(np.mean(v, axis=0) if v else np.zeros(32))
    return pd.DataFrame(vectors, index=days), kwh, sentences


st.title("⚡ Household Power Consumption Forecast")
st.write("Predict **next-day energy use** and find the **usage pattern** of the latest day "
         "using Word2Vec day embeddings.")

st.caption("Try a sample week:")
cols = st.columns(3)
for col, name, label in zip(cols, ["low", "typical", "high"], ["🟢 Low", "🟡 Typical", "🔴 High"]):
    if col.button(label, use_container_width=True):
        st.session_state.sample = name

upload = st.file_uploader("Or upload minute-level data (at least 7 full days)", type=["csv", "txt"])
source = upload
if source is None and "sample" in st.session_state:
    source = BASE_DIR / f"sample_{st.session_state.sample}.csv"
    st.info(f"Using the {st.session_state.sample} usage sample.")

if st.button("Predict", type="primary", use_container_width=True):
    if source is None:
        st.warning("Choose a sample or upload a file.")
        st.stop()
    try:
        D, kwh, sentences = preprocess(read_data(source))
    except Exception as e:
        st.error(f"Could not read the data: {e}")
        st.stop()

    past = pd.date_range(end=D.index.max(), periods=7) if len(D) else []
    if len(D) < 7 or not past.isin(D.index).all():
        st.warning("The latest 7 days must be consecutive, each with at least 20 valid hours.")
        st.stop()

    target = past[-1] + pd.Timedelta(days=1)
    dow, doy = 2 * np.pi * target.dayofweek / 7, 2 * np.pi * target.dayofyear / 365.25
    x = np.r_[D.loc[past[-1]], D.loc[past].mean(), kwh.loc[past],
              np.sin(dow), np.cos(dow), np.sin(doy), np.cos(doy)]
    z = model.predict(scaler.transform(x.reshape(1, -1)), verbose=0)[0, 0]
    forecast = max(0.0, float(z * meta["y_std"] + meta["y_mean"]))

    cluster = int(kmeans.predict(D.loc[[past[-1]]].values.astype(kmeans.cluster_centers_.dtype))[0])
    ranking = sorted(meta["cluster_kwh"], key=meta["cluster_kwh"].get)

    a, b = st.columns(2)
    a.metric(f"Forecast for {target:%d %b %Y}", f"{forecast:.1f} kWh",
             f"{forecast - kwh.loc[past[-1]]:+.1f} vs previous day", delta_color="inverse")
    b.metric("Latest day's cluster", f"#{cluster}",
             f"usage rank {ranking.index(cluster) + 1} of {len(ranking)}", delta_color="off")
    st.caption(f"Average test error of the model: ±{meta['mae']:.1f} kWh. "
               f"Cluster average: {meta['cluster_kwh'][cluster]:.1f} kWh/day.")
    st.subheader("Last 7 days (kWh)")
    st.bar_chart(kwh.loc[past])
    with st.expander("Preprocessing Details"):
        st.write("**Words for the latest day:**", sentences[past[-1]])
