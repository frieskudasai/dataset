# Sleep Health and Lifestyle – Final Python Project
# Dataset: Sleep Health and Lifestyle Dataset (Kaggle)
# Student: Mariyam Babayeva

# 1. Imports

import re
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def main():

    # 2. Load raw data

    RAW_CSV = "https://raw.githubusercontent.com/frieskudasai/Macro/refs/heads/main/Sleep_health_and_lifestyle_dataset.csv"

    df = pd.read_csv(RAW_CSV)

    # 3. Data cleaning & wrangling


    # Standardize column names
    def snake_case(s):
        s = s.strip().lower()
        s = re.sub(r"[^a-z0-9]+", "_", s)
        s = re.sub(r"_+", "_", s)
        return s.strip("_")

    df.columns = [snake_case(c) for c in df.columns]

    # Remove ID column (not useful for analysis)
    df = df.drop(columns=["person_id"], errors="ignore")

    # Clean categorical fields
    df["sleep_disorder"] = df["sleep_disorder"].fillna("None").astype(str).str.strip()
    df["bmi_category"] = df["bmi_category"].astype(str).str.strip()
    df["gender"] = df["gender"].astype(str).str.strip()
    df["occupation"] = df["occupation"].astype(str).str.strip()

    # Split blood pressure into systolic / diastolic
    bp = df["blood_pressure"].astype(str).str.split("/", expand=True)
    df["systolic"] = pd.to_numeric(bp[0], errors="coerce")
    df["diastolic"] = pd.to_numeric(bp[1], errors="coerce")
    df = df.drop(columns=["blood_pressure"], errors="ignore")

    # Convert numeric columns
    numeric_cols = [
        "age", "sleep_duration", "quality_of_sleep",
        "physical_activity_level", "stress_level",
        "heart_rate", "daily_steps",
        "systolic", "diastolic"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Missingness report ---
    missing = df.isna().mean().sort_values(ascending=False).to_frame("missing_rate")
    print(missing)

    # --- Basic range checks (set to NaN if invalid) ---
    df.loc[(df["sleep_duration"] <= 0) | (df["sleep_duration"] > 24), "sleep_duration"] = np.nan

    # If your dataset uses 1-10 scales, enforce them
    df.loc[(df["stress_level"] < 1) | (df["stress_level"] > 10), "stress_level"] = np.nan
    df.loc[(df["quality_of_sleep"] < 1) | (df["quality_of_sleep"] > 10), "quality_of_sleep"] = np.nan

    # --- Impute numeric columns with median (simple, acceptable for class projects) ---
    key_numeric = ["sleep_duration","quality_of_sleep","physical_activity_level","stress_level",
                "heart_rate","daily_steps","systolic","diastolic","age"]
    for c in key_numeric:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median())


    # Remove duplicates
    df = df.drop_duplicates()


    # 4. Feature engineering


    df["is_short_sleep"] = (df["sleep_duration"] < 6).astype(int)
    df["is_high_stress"] = (df["stress_level"] >= 7).astype(int)

    df["sleep_duration_category"] = pd.cut(
        df["sleep_duration"],
        bins=[0, 6, 7, 24],
        labels=["short", "normal", "long"],
        include_lowest=True
    )


    # 5. Rule-based sleep risk logic

    def sleep_risk(row):
        score = 0
        if row["sleep_duration"] < 6:
            score += 2
        if row["stress_level"] >= 7:
            score += 2
        if row["physical_activity_level"] < 30:
            score += 1
        if row["bmi_category"] != "Normal":
            score += 1

        if score >= 4:
            return "High"
        elif score >= 2:
            return "Medium"
        return "Low"

    df["sleep_risk"] = df.apply(sleep_risk, axis=1)

    # Save cleaned dataset
    df.to_csv("clean_sleep_health.csv", index=False)


    # 6. Exploratory Data Analysis

    # RQ1: correlations with sleep outcomes
    targets = ["sleep_duration", "quality_of_sleep"]
    drivers = ["stress_level", "physical_activity_level", "daily_steps", "systolic", "diastolic", "heart_rate", "age"]
    print(df[drivers + targets].corr()[targets].sort_values(by="sleep_duration", ascending=False))

    # RQ2: high-risk composition
    risk_share = (
        df.groupby(["sleep_risk"])["sleep_risk"].size()
        .to_frame("count")
        .assign(pct=lambda x: x["count"] / x["count"].sum())
    )
    print(risk_share)

    print(df.groupby(["sleep_risk","bmi_category"])["sleep_duration"].mean().round(2))
    print(df.groupby(["sleep_risk","occupation"])["quality_of_sleep"].mean().round(2).sort_values(ascending=False))


    print(df.describe())


    # 7. Visualizations (8 plots)


    # 1. Histogram – Sleep Duration
    plt.figure()
    plt.hist(df["sleep_duration"].dropna(), bins=20)
    plt.title("Sleep Duration Distribution")
    plt.xlabel("Hours")
    plt.ylabel("Count")
    plt.savefig('figures/Histogram – Sleep Duration')
    plt.close()

    # 2. Boxplot – Quality of Sleep by Gender
    plt.figure()
    df.boxplot(column="quality_of_sleep", by="gender")
    plt.title("Quality of Sleep by Gender")
    plt.suptitle("")
    plt.savefig('figures/Boxplot – Quality of Sleep by Gender')
    plt.close()

    # 3. Boxplot – Quality of Sleep by BMI
    plt.figure()
    df.boxplot(column="quality_of_sleep", by="bmi_category")
    plt.title("Quality of Sleep by BMI Category")
    plt.suptitle("")
    plt.savefig('figures/Boxplot – Quality of Sleep by BMI')
    plt.close()

    # 4. Bar – Average Sleep Duration by Occupation
    plt.figure(figsize=(10,5))
    avg_sleep_occ = df.groupby("occupation")["sleep_duration"].mean().sort_values()
    avg_sleep_occ.plot(kind="barh")
    plt.title("Average Sleep Duration by Occupation")
    plt.xlabel("Hours")
    plt.tight_layout()
    plt.savefig('figures/Bar – Average Sleep Duration by Occupation')
    plt.close()
    

    # 5. Scatter – Physical Activity vs Sleep Quality
    plt.figure()
    plt.scatter(df["physical_activity_level"], df["quality_of_sleep"])
    plt.xlabel("Physical Activity Level")
    plt.ylabel("Quality of Sleep")
    plt.title("Activity vs Sleep Quality")
    plt.savefig('figures/Scatter – Physical Activity vs Sleep Quality')
    plt.close()

    # 6. Scatter – Stress vs Sleep Duration
    plt.figure(figsize=(6,4))
    plt.scatter(df["stress_level"], df["sleep_duration"], alpha=0.6)
    plt.xlabel("Stress Level")
    plt.ylabel("Sleep Duration")
    plt.title("Stress vs Sleep Duration")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/Scatter – Stress vs Sleep Duration')
    plt.close()


    # 7. Bar – Sleep Disorder Counts
    df["sleep_disorder"].value_counts().plot(kind="bar")
    plt.title("Sleep Disorder Distribution")
    plt.ylabel("Count")
    plt.savefig('figures/Bar – Sleep Disorder Counts')
    plt.close()

    # 8. Heatmap – Correlation Matrix
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(8,6))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Matrix (Numeric Features)")
    plt.tight_layout()
    plt.savefig('figures/Heatmap – Correlation Matrix')
    plt.close()


    # 8. SQL Integration (SQLite)

    conn = sqlite3.connect("sleep.db")
    df.to_sql("sleep_data", conn, if_exists="replace", index=False)

    # Aggregation query
    query_avg_bmi = """
    SELECT bmi_category, ROUND(AVG(sleep_duration),2) AS avg_sleep
    FROM sleep_data
    GROUP BY bmi_category;
    """
    print(pd.read_sql_query(query_avg_bmi, conn))

    # Filter query
    query_filter = """
    SELECT *
    FROM sleep_data
    WHERE stress_level >= 7 AND sleep_duration < 6;
    """
    print(pd.read_sql_query(query_filter, conn).head())

    conn.close()

    conn = sqlite3.connect("sleep.db")
    df.to_sql("sleep_data", conn, if_exists="replace", index=False)

    # Create a lookup table
    occ_group = pd.DataFrame({
        "occupation": df["occupation"].dropna().unique(),
    })
    # Simple grouping rule (edit as you like)
    occ_group["occ_group"] = np.where(
        occ_group["occupation"].str.contains("Doctor|Nurse|Engineer", case=False, na=False),
        "STEM/Healthcare",
        "Other"
    )
    occ_group.to_sql("occupation_lookup", conn, if_exists="replace", index=False)

    # JOIN query (meets requirement)
    join_query = """
    SELECT o.occ_group,
        s.bmi_category,
        ROUND(AVG(s.sleep_duration),2) AS avg_sleep,
        ROUND(AVG(s.quality_of_sleep),2) AS avg_quality,
        COUNT(*) AS n
    FROM sleep_data s
    JOIN occupation_lookup o
    ON s.occupation = o.occupation
    GROUP BY o.occ_group, s.bmi_category
    ORDER BY n DESC;
    """
    print(pd.read_sql_query(join_query, conn))
    conn.close()



    # 9. End of script

    print("Project execution completed.")


if __name__ == "__main__":
    main()