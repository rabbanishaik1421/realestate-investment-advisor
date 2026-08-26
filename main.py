# Load Pandas Library
import pandas as pd

# Load matplotlib
import matplotlib.pyplot as plt

# Load seaborn
import seaborn as sns

# Load CSV
data = pd.read_csv("india_housing_prices.csv")
df = pd.DataFrame(data)
# print(df.head())

# Missing and Duplicated Value Check
# print(df.isnull().sum())
# print(df.duplicated().mean()*100)

'''plt.hist(df["Price_in_Lakhs"])
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Properties")
plt.show()'''

# Bivariant Analysis - Property size affect price
'''plt.scatter(df["Price_in_Lakhs"], df["Price_per_SqFt"])
plt.title("Property size affect price")
plt.xlabel("Price in Lakhs")
plt.ylabel('Price per SqFt')
plt.show()'''

# Multivariate analysis
'''correlation = df.corr(numeric_only=True)
print(correlation)'''

'''columns = [
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Size_in_SqFt",
    "BHK"
]

correlation = df[columns].corr()
print(correlation)'''

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Matrix")
plt.show()