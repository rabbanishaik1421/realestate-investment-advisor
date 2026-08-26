# Load Pandas Library
import pandas as pd

# Load matplotlib
import matplotlib.pyplot as plt

# Load seaborn
import seaborn as sns

# Load CSV
data = pd.read_csv("india_housing_prices.csv")
df = pd.DataFrame(data)

# Exploratory Data Analysis
# 1 What is distribution of property prices
'''plt.hist(df["Price_per_SqFt"])
plt.title("Price Distribution")
plt.xlabel("Price Distribution")
plt.ylabel("Properties")
plt.show()
'''

'''plt.hist(df['Price_in_Lakhs'])
plt.title("Price in Lakhs")
plt.xlabel("Price Distribution")
plt.ylabel("Properties")
plt.show()'''

# 2. What is the distribution of property sizes?
'''plt.hist(df["Size_in_SqFt"])
plt.title("Distribution of Property sizes")
plt.xlabel("Size in SqFt")
plt.ylabel("Properties")
plt.show()'''

# 3. How does the price per sq ft vary by property type?
'''proptype_prices = df.groupby("Property_Type")["Price_per_SqFt"].mean()
plt.bar(proptype_prices.index, proptype_prices.values)
plt.title("Price per SqFt under Property Type")
plt.xlabel("Price per SqFt")
plt.ylabel("Property Type")
plt.show()'''

# 4. Is there a relationship between property size and price?
# print(correlation)
'''plt.scatter(
    df["Size_in_SqFt"],
    df["Price_in_Lakhs"]
)

plt.xlabel("Size in SqFt")
plt.ylabel("Price in Lakhs")
plt.title("Relationship Between Property Size and Price")
plt.show()'''

'''plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="Size_in_SqFt",
    y="Price_in_Lakhs"
)

plt.xlabel("Size in SqFt")
plt.ylabel("Price in Lakhs")
plt.title("Relationship Between Property Size and Price")

plt.show()'''

# 5. Are there any outliers in price per sq ft or property size?
Q1 = df[["Price_per_SqFt", "Size_in_SqFt"]].quantile(0.25)
Q3 = df[["Price_per_SqFt", "Size_in_SqFt"]].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5*IQR
upper_bound = Q3 + 1.5*IQR

# print("Lower Bound", lower_bound)
# print("Upper Bound", upper_bound)

# Outliers
outliers = df[
    (df["Price_per_SqFt"] < lower_bound["Price_per_SqFt"]) |
    (df["Price_per_SqFt"] > upper_bound["Price_per_SqFt"]) |
    (df["Size_in_SqFt"] < lower_bound["Size_in_SqFt"]) | 
    (df["Size_in_SqFt"] > upper_bound["Size_in_SqFt"])
]

# print(outliers)
# Price Outliers
price_outliers = df[
    (df["Price_per_SqFt"] < lower_bound["Price_per_SqFt"]) |
    (df["Price_per_SqFt"] > upper_bound["Price_per_SqFt"])
]
# print(len(price_outliers))

size_outliers = df[
    (df["Size_in_SqFt"] < lower_bound["Size_in_SqFt"]) | 
    (df["Size_in_SqFt"] > upper_bound["Size_in_SqFt"])
]
# print(len(size_outliers))

plt.boxplot(df["Price_per_SqFt"].dropna())
plt.title("Price per SqFt")
# plt.show()

plt.boxplot(df["Size_in_SqFt"])
plt.title("Property Size in SqFt")
# plt.show()

# 6. What is the average price per sq ft by state?
average_price = df.groupby("State")["Price_per_SqFt"].mean()
# print(average_price)

# 7. What is the average property price by city?
average_price = df.groupby("City")['Price_in_Lakhs'].mean()
# print(average_price)

# 8. What is the median age of properties by locality?
locality_median = df.groupby("Locality")["Age_of_Property"].median()
# print(locality_median)

# 9. How is BHK distributed across cities?
plt.hist(df["BHK"].dropna(), df["City"].dropna())
plt.title("BHK distributed across cities")
plt.xlabel("BHK")
plt.ylabel("Cities")
plt.show()


