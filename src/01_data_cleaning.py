import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("data/zephyrlink_customers_raw.csv",
                 dtype=str, keep_default_na=False)

print("Original Shape:", df.shape)

# 2. Rename column
df.rename(columns={"CustomerID": "Customer ID"}, inplace=True)

# 3. Remove extra spaces
df.columns = df.columns.str.strip()

for col in df.columns:
    df[col] = df[col].str.strip()

# 4. Remove exact duplicates
print("Duplicate Rows:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# 5. Handle conflicting Customer IDs
conflict_mask = df.duplicated(
    subset=["Customer ID"], keep=False
)

conflict_backup = df.loc[conflict_mask].copy()

df["Conflict_Flag"] = conflict_mask

# Provisionally retain the first record
df.drop_duplicates(
    subset=["Customer ID"], keep="first", inplace=True
)

# 6. Convert numeric columns
numeric_cols = [
    "Monthly Charges",
    "TotalCharges",
    "tenure (months)",
    "Support Tickets (90d)",
    "Avg Monthly Data GB"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 7. Correct abnormal monthly charges
# Assumption: values above 5000 are stored in paise
mask = df["Monthly Charges"] > 5000

df.loc[mask, "Monthly Charges"] = (
    df.loc[mask, "Monthly Charges"] / 100
)

# 8. Handle missing monthly charges
df["Missing_Charges_Flag"] = df["Monthly Charges"].isna()

df["Monthly Charges"] = df["Monthly Charges"].fillna(
    df.groupby("plan")["Monthly Charges"].transform("median")
)

# 9. Handle missing TotalCharges
mask = (
    df["TotalCharges"].isna()
    & (df["tenure (months)"] == 0)
)

df.loc[mask, "TotalCharges"] = 0

# Estimate remaining missing TotalCharges
mask = df["TotalCharges"].isna()

df.loc[mask, "TotalCharges"] = (
    df.loc[mask, "Monthly Charges"]
    * df.loc[mask, "tenure (months)"]
)

# 10. Correct abnormal tenure
mask = (
    (df["tenure (months)"] < 0)
    | (df["tenure (months)"] == 999)
)

df.loc[mask, "tenure (months)"] = (
    df.loc[mask, "TotalCharges"]
    / df.loc[mask, "Monthly Charges"]
).round()

# 11. Convert date columns
df["signup_date"] = pd.to_datetime(
    df["signup_date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

df["Churn Date"] = pd.to_datetime(
    df["Churn Date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

# 12. Handle missing churn dates
mask = (
    (df["Churn"] == "Yes")
    & df["Churn Date"].isna()
)

df.loc[mask, "Churn Date"] = df.loc[mask].apply(
    lambda row: row["signup_date"] + pd.DateOffset(
        months=int(row["tenure (months)"])
    ),
    axis=1
)

# 13. Handle missing support tickets
df["Missing_Tickets_Flag"] = (
    df["Support Tickets (90d)"].isna()
)

df["Support Tickets (90d)"] = (
    df["Support Tickets (90d)"].fillna(
        df["Support Tickets (90d)"].median()
    )
)

# 14. Handle abnormal data usage
mask = df["Avg Monthly Data GB"] == 9999

usage_backup = df.loc[mask].copy()

df["High_Usage_Flag"] = mask

df.loc[mask, "Avg Monthly Data GB"] = (
    df.groupby("plan")["Avg Monthly Data GB"]
    .transform(lambda x: x[x != 9999].median())
    .loc[mask]
)

# 15. Handle missing gender
df["Missing_Gender_Flag"] = df["gender"] == ""

df.loc[df["gender"] == "", "gender"] = "Unknown"

# 16. Handle missing age band
df["Missing_Age_Flag"] = df["Age Band"] == ""

df.loc[df["Age Band"] == "", "Age Band"] = "Unknown"

# 17. Reset index
df.reset_index(drop=True, inplace=True)

# 18. Final validation
print("\nFinal Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print(
    "Duplicate Customer IDs:",
    df["Customer ID"].duplicated().sum()
)

print("\nEmpty Strings:")
print((df.select_dtypes(include="object") == "").sum())

print("\nInfinite Values:")
print(np.isinf(df[numeric_cols]).sum())

# 19. Logical validation
print("\nZero charges with positive tenure:")
print(df[
    (df["TotalCharges"] == 0)
    & (df["tenure (months)"] > 0)
])

print("\nPositive charges with zero tenure:")
print(df[
    (df["TotalCharges"] > 0)
    & (df["tenure (months)"] == 0)
])

print("\nChurned customers without churn date:")
print(df[
    (df["Churn"] == "Yes")
    & df["Churn Date"].isna()
])

print("\nNon-churned customers with churn date:")
print(df[
    (df["Churn"] == "No")
    & df["Churn Date"].notna()
])

print("\nChurn date before signup date:")
print(df[
    df["Churn Date"] < df["signup_date"]
])

# 20. Export cleaned dataset
df.to_csv("zephyrlink_customers_cleaned.csv", index=False)

conflict_backup.to_csv(
    "conflicting_customers_backup.csv", index=False
)

usage_backup.to_csv(
    "abnormal_usage_backup.csv", index=False
)

print("\nData cleaning completed.")