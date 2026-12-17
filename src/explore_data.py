
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

sns.set_theme(style="whitegrid")

# --------------------------------
# 1. FAILURE DISTRIBUTION
# --------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Machine failure")

plt.title("Normal vs Failed Machines")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")

plt.savefig("assets/failure_distribution.png")
plt.show()


# --------------------------------
# 2. FAILURE RATE BY MACHINE TYPE
# --------------------------------

type_failure = df.groupby("Type")["Machine failure"].mean() * 100

print("\nFailure rate by machine type (%):")
print(type_failure)

plt.figure(figsize=(7, 5))

sns.barplot(x=type_failure.index, y=type_failure.values)

plt.title("Failure Rate by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate (%)")

plt.savefig("assets/failure_by_type.png")
plt.show()


# --------------------------------
# 3. SENSOR CORRELATION
# --------------------------------

numeric_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

correlation = df[numeric_columns].corr()

print("\nCorrelation with Machine Failure:")
print(correlation["Machine failure"].sort_values(ascending=False))

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("assets/correlation_heatmap.png")
plt.show()


# --------------------------------
# 4. SENSOR VALUES VS FAILURE
# --------------------------------

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for column in sensor_columns:

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x="Machine failure",
        y=column
    )

    plt.title(f"{column} vs Machine Failure")
    plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")

    filename = column.split(" [")[0].lower().replace(" ", "_")

    plt.tight_layout()
    plt.savefig(f"assets/{filename}_boxplot.png")
    plt.show()


# --------------------------------
# 5. FAILURE CATEGORY DISTRIBUTION
# --------------------------------

failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\nFailure category counts:")
print(df[failure_columns].sum())

print("\nEDA completed successfully!")
