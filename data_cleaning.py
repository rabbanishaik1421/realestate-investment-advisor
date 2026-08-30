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
'''bhk_city = pd.crosstab(df["BHK"], df["City"])
bhk_city.plot(kind="bar", figsize=(10, 6))
plt.title("BHK distributed across cities")
plt.xlabel("BHK")
plt.ylabel("Cities")
plt.show()'''

# 10. What are the price trends for the top 5 most expensive localities?
'''# locality_price = df.groupby("Locality")["Price_in_Lakhs"].idxmax()
# print(locality_price)

locality_price = df.groupby("Locality")["Price_in_Lakhs"].mean().sort_values(ascending=False).head(5)
print(locality_price)
locality_price.plot(kind="bar", figsize=(10, 6))
plt.title("Price trends for the top 5 most expensive localities")
plt.xlabel("Locality")
plt.ylabel("Price")
plt.show()'''

# 11. How are numeric features correlated with each other?
'''correlation = df.corr(numeric_only=True)
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.show()'''

# 12. How do nearby schools relate to price per sq ft?
'''nearby_schools_price = df.groupby("Nearby_Schools")["Price_per_SqFt"].mean().sort_index()
# print(nearby_schools_price)
nearby_schools_price.plot(kind="bar", figsize=(10,6))
plt.legend()
plt.show()'''

# 13. How do nearby hospitals relate to price per sq ft?
'''nearby_hospital_price = df.groupby("Nearby_Hospitals")["Price_per_SqFt"].mean().sort_index()
nearby_hospital_price.plot(kind="bar", figsize=(10, 6))
plt.title("Nearby hospitals to Price per sqft")
plt.show()'''

# 14. How does price vary by furnished status?
'''furniture_status_price = df.groupby("Furnished_Status")["Price_in_Lakhs"].mean().sort_index()
# print(furniture_status_price)
furniture_status_price.plot(kind="bar", figsize=(10,6))
plt.title("Furnished status vs price")
plt.xlabel("Furnished Status")
plt.ylabel("Price")
plt.show()'''

# 15. How does price per sq ft vary by property facing direction?
'''facing_price = df.groupby("Facing")["Price_in_Lakhs"].mean().sort_index()
facing_price.plot(kind="bar", figsize=(7,5))
plt.title("Property facing direction vs price")
plt.xlabel("Property Facing")
plt.ylabel("Price")
plt.show()'''

# 16. How many properties belong to each owner type?
'''ownertype_count = df["Owner_Type"].value_counts()
ownertype_count.plot(kind="bar", figsize=(7,5))
plt.xlabel('Owner Type')
plt.ylabel("Property Count")
plt.show()'''

# 17. How many properties are available under each availability status?

'''availability_status = df["Availability_Status"].value_counts()

# print(availability_status)
availability_status.plot(
    kind="bar",
    figsize=(7, 5)
)

plt.title("Properties by Availability Status")
plt.xlabel("Availability Status")
plt.ylabel("Number of Properties")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()'''

# 18. Does parking space affect property price?
'''parking_space = df.groupby("Parking_Space")['Price_in_Lakhs'].mean()
parking_space.plot(
    kind="bar",
    figsize=(8,5)
)
plt.title('Parking space vs property price')
plt.xlabel("Parking Space")
plt.ylabel("Price in Lakhs")
plt.show()'''

# 19. How do amenities affect price per sq ft?
'''amenities = df.groupby("Amenities")["Price_per_SqFt"].mean().head(5)
amenities.plot(kind="bar", figsize=(8,5))
plt.title("Amenities vs Price")
plt.xlabel("Amenities")
plt.ylabel("Price")
plt.show()'''

# 20. How does public transport accessibility relate to price per sq ft or investment potential?
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Public_Transport_Accessibility"],
    df["Price_per_SqFt"]
)

plt.title("Public Transport Accessibility vs Price per SqFt")
plt.xlabel("Public Transport Accessibility")
plt.ylabel("Price per SqFt")

plt.show()