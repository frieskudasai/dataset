# app.py
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sleep Health Dashboard", layout="wide")
st.title("Sleep Health and Lifestyle Dashboard")

# Load cleaned data produced by main.py
DATA_PATH = "clean_sleep_health.csv"

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

df = load_data(DATA_PATH)

# Sidebar filters
st.sidebar.header("Filters")

gender_opts = sorted(df["gender"].dropna().unique())
bmi_opts = sorted(df["bmi_category"].dropna().unique())
occ_opts = sorted(df["occupation"].dropna().unique())
risk_opts = sorted(df["sleep_risk"].dropna().unique())
disorder_opts = sorted(df["sleep_disorder"].dropna().unique())

gender = st.sidebar.multiselect("Gender", gender_opts, default=gender_opts)
bmi = st.sidebar.multiselect("BMI Category", bmi_opts, default=bmi_opts)
occupation = st.sidebar.multiselect("Occupation", occ_opts, default=occ_opts)
risk = st.sidebar.multiselect("Sleep Risk", risk_opts, default=risk_opts)
disorder = st.sidebar.multiselect("Sleep Disorder", disorder_opts, default=disorder_opts)

f = df[
    df["gender"].isin(gender)
    & df["bmi_category"].isin(bmi)
    & df["occupation"].isin(occupation)
    & df["sleep_risk"].isin(risk)
    & df["sleep_disorder"].isin(disorder)
].copy()

# Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", len(f))
c2.metric("Avg Sleep Duration", round(f["sleep_duration"].mean(), 2) if len(f) else 0)
c3.metric("Avg Sleep Quality", round(f["quality_of_sleep"].mean(), 2) if len(f) else 0)
c4.metric("High Stress Rate", f"{round(100 * f['is_high_stress'].mean(), 1)}%" if len(f) else "0%")

st.divider()

# Table
st.subheader("Filtered Data")
st.dataframe(f, use_container_width=True)

st.divider()
st.subheader("Charts")

c1, c2 = st.columns(2)

with c1:
    st.write("Sleep Duration by BMI Category (Box)")
    if len(f):
        st.vega_lite_chart(
            f,
            {
                "mark": {"type": "boxplot"},
                "encoding": {
                    "x": {"field": "bmi_category", "type": "nominal", "sort": "-y"},
                    "y": {"field": "sleep_duration", "type": "quantitative"},
                },
            },
            use_container_width=True,
        )

with c2:
    st.write("Quality of Sleep by Sleep Disorder (Box)")
    if len(f):
        st.vega_lite_chart(
            f,
            {
                "mark": {"type": "boxplot"},
                "encoding": {
                    "x": {"field": "sleep_disorder", "type": "nominal"},
                    "y": {"field": "quality_of_sleep", "type": "quantitative"},
                },
            },
            use_container_width=True,
        )

c3, c4 = st.columns(2)

with c3:
    st.write("Avg Sleep Duration by Occupation (Top 10)")
    if len(f):
        tmp = (
            f.groupby("occupation")["sleep_duration"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        st.bar_chart(tmp, x="occupation", y="sleep_duration")

with c4:
    st.write("Avg Sleep Quality by Occupation (Top 10)")
    if len(f):
        tmp = (
            f.groupby("occupation")["quality_of_sleep"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        st.bar_chart(tmp, x="occupation", y="quality_of_sleep")

c5, c6 = st.columns(2)

with c5:
    st.write("Sleep Risk by BMI Category (Counts)")
    if len(f):
        tmp = (
            f.groupby(["bmi_category", "sleep_risk"])
            .size()
            .reset_index(name="count")
        )
        st.vega_lite_chart(
            tmp,
            {
                "mark": "bar",
                "encoding": {
                    "x": {"field": "bmi_category", "type": "nominal"},
                    "y": {"field": "count", "type": "quantitative"},
                    "color": {"field": "sleep_risk", "type": "nominal"},
                },
            },
            use_container_width=True,
        )

with c6:
    st.write("Heart Rate vs Quality of Sleep (Scatter)")
    if len(f):
        st.scatter_chart(f, x="heart_rate", y="quality_of_sleep")
