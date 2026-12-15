
# ==========================================
# CUSTOMER CHURN PREDICTION
# EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# STEP 1: Import libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# STEP 2: Load dataset

df = pd.read_csv("data/Telco-Customer-Churn.csv")


# STEP 3: Display first five records

print("\nFIRST FIVE RECORDS")
print(df.head())


# STEP 4: Check dataset dimensions

print("\nDATASET SHAPE")
print(df.shape)


# STEP 5: Check column names

print("\nCOLUMN NAMES")
print(df.columns.tolist())


# STEP 6: Check data types and information

print("\nDATASET INFORMATION")
df.info()


# STEP 7: Statistical summary

print("\nSTATISTICAL SUMMARY")
print(df.describe())


# STEP 8: Check missing values

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("\nMISSING VALUES")
print(df.isnull().sum())


# STEP 9: Check duplicate records

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())


# STEP 10: Check target variable distribution

print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())

print("\nCHURN PERCENTAGE")
print(df["Churn"].value_counts(normalize=True) * 100)


# ==========================================
# DATA VISUALIZATION
# ==========================================

# STEP 11: Churn distribution

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")

plt.show()


# STEP 12: Contract type vs churn

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# STEP 13: Customer tenure vs churn

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.show()


# STEP 14: Monthly charges vs churn

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.show()


# STEP 15: Payment method vs churn

sns.countplot(
    data=df,
    x="PaymentMethod",
    hue="Churn"
)

plt.title("Payment Method vs Churn")
plt.xticks(rotation=30)
plt.tight_layout()

plt.show()


# STEP 16: Internet service vs churn

sns.countplot(
    data=df,
    x="InternetService",
    hue="Churn"
)

plt.title("Internet Service vs Customer Churn")
plt.tight_layout()

plt.show()


print("\nEDA COMPLETED SUCCESSFULLY!")
