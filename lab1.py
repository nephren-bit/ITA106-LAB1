import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('ITA105_Lab_1.csv')

print(df.head(10))

print("Số dòng và số cột:", df.shape)
print(df.dtypes)

print("Trung bình:", df.mean(numeric_only=True))
print("Giá trị lớn nhất:", df.max(numeric_only=True))
print("Giá trị nhỏ nhất:", df.min(numeric_only=True))
print("Độ lệch chuẩn:", df.std(numeric_only=True))

print(df.describe())

numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns

for col in numeric_columns:
    plt.figure(figsize=(6,4))
    plt.hist(df[col].dropna(), bins=20)
    plt.title(f'Histogram of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.show()

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    plt.figure(figsize=(6,4))
    df[col].value_counts().plot(kind='bar')
    plt.title(f'Bar Chart of {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.show()

print(df.isnull().sum())
df_drop = df.dropna()
df['Price'].fillna(df['Price'].mean(), inplace=True)

print(df.duplicated().sum())
df = df.drop_duplicates()

scaler = StandardScaler()

numeric_cols = ['Price', 'StockQuantity', 'Rating']

df_standardized = df.copy()
df_standardized[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print(df_standardized.head())

plt.figure(figsize=(8,5))
sns.boxplot(data=df[numeric_cols])
plt.title('Before Cleaning')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(data=df_standardized[numeric_cols])
plt.title('After Cleaning and Standardization')
plt.show()