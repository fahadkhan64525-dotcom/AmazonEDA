# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Load Dataset
data1 = pd.read_csv(r'C:\Users\DELL\Downloads\credits.csv\credits.csv')
data2 = pd.read_csv(r'C:\Users\DELL\Downloads\titles.csv\titles.csv')
data1.head()
data2.head()
# Dataset Rows & Columns count
data1.shape
data2.shape
# Dataset Info
data1.info()
data2.info()
# Dataset Duplicate Value Count
data1.duplicated().sum()
data2.duplicated().sum()
# Missing Values/Null Values Count
data1.isnull().sum()
data2.isnull().sum()
data1.dropna(inplace=True)
data2.dropna(inplace=True)
# Visualizing the missing values
data1.isnull().sum().plot(kind='bar')
data2.isnull().sum().plot(kind='bar')
# Dataset Columns
data1.columns
data2.columns
# Dataset Describe
data1.describe()
data2.describe()
# Check Unique Values for each variable.
data1.nunique()
data2.nunique()
# Write your code to make your dataset analysis ready.
marge = pd.merge(data1, data2, on='id')
marge.head()

# Chart - 1 visualization code
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(marge['imdb_score'], bins=20)
plt.title("IMDb Score Distribution")
plt.show()

# Chart - 2 visualization code
marge['release_year'].value_counts().sort_index().plot()
plt.title("Movies Released per Year")
plt.show()

# Chart - 3 visualization code
marge['type'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title("Content Type Distribution")
plt.show()

# Chart - 4 visualization code
marge['genres'].value_counts().head(10).plot(kind='bar')
plt.title("Top Genres")
plt.show()

# Chart - 5 visualization code
marge['production_countries'].value_counts().head(10).plot(kind='bar')
plt.title("Top Countries")
plt.show()

# Chart - 6 visualization code
sns.scatterplot(x='runtime', y='imdb_score', data=marge)
plt.title("Runtime vs IMDb Score")
plt.show()

# Chart - 7 visualization code
correlation_coefficient = marge['imdb_score'].corr(marge['imdb_votes'])
print(f"Correlation between IMDb Score and IMDb Votes: {correlation_coefficient:.2f}")

sns.scatterplot(x='imdb_score', y='imdb_votes', data=marge)
plt.title('IMDb Score vs. IMDb Votes')
plt.xlabel('IMDb Score')
plt.ylabel('IMDb Votes')
plt.show()

# Chart - 8 visualization code
marge['name'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Actors")
plt.show()

# Chart - 9 visualization code
sns.countplot(x='role', data=marge)
plt.title("Role Distribution")
plt.show()

# Chart - 10 visualization code
sns.boxplot(x='type', y='imdb_score', data=marge)
plt.title("IMDb Score by Content Type")
plt.show()

# Chart - 11 visualization code
sns.scatterplot(x='tmdb_popularity', y='imdb_score', data=marge)
plt.title("Popularity vs IMDb Score")
plt.show()

# Chart - 12 visualization code
sns.countplot(x='age_certification', data=marge)
plt.xticks(rotation=45)
plt.title("Age Certification")
plt.show()

# Chart - 13 visualization code
top_movies = marge.sort_values(by='imdb_score', ascending=False).head(10)
sns.barplot(x='imdb_score', y='title', data=top_movies)
plt.title("Top Rated Movies")
plt.show()

# Correlation Heatmap visualization code
sns.heatmap(marge.corr(numeric_only=True), annot=True)
plt.title("Correlation Matrix")
plt.show()

# Pair Plot visualization code
cols = ['imdb_score', 'tmdb_popularity', 'runtime', 'release_year']

sns.pairplot(marge[cols])
plt.suptitle("Pair Plot of Numerical Features", y=1.02)
plt.show()