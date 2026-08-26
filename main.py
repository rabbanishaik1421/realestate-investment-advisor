# Import Pandas
import pandas as pd

# Load CSV // Indai Housing Prices
data = pd.read_csv("india_housing_prices.csv")

# Load DataFrame
df = pd.DataFrame(data)
# print(df.head())
# print(df.tail(5))
# print(df.info())
# print(df.describe())

# Missing Values
# print(df.isnull().sum())
# print(df.isnull().mean() * 100)

# Duplicated Analysis
print(df.duplicated().sum())