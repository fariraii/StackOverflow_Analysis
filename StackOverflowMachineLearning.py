import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
from scipy.cluster.hierarchy import dendrogram, linkage
from yellowbrick.cluster import KElbowVisualizer, SilhouetteVisualizer
from sklearn.metrics import ConfusionMatrixDisplay
import warnings

# Set plotting style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load the data
survey = pd.read_csv("/kaggle/input/stack-overflow-annual-developer-survey-2024/survey_results_public.csv")

# Basic information about the dataset
print(f"Dataset shape: {survey.shape}")
print(f"Number of columns: {len(survey.columns)}")

# Select the most relevant features for income prediction
# Excluding Age since we've found it contains only NaN values
selected_features = [
    # Demographics and location
    'Country',          # Location is a major factor in compensation
    
    # Education and experience
    'EdLevel',          # Education level often impacts salary
    'YearsCodePro',     # Professional experience is crucial for income
    
    # Employment details
    'DevType',          # Different developer roles have different pay scales
    'RemoteWork',       # Remote work status can affect compensation
    'OrgSize',          # Company size often correlates with compensation
    'Employment',       # Full-time vs freelance vs contract impacts income
    
    # Technical expertise
    'LanguageHaveWorkedWith',  # Programming languages expertise
    'DatabaseHaveWorkedWith',  # Database knowledge
    
    # Target variable
    'ConvertedCompYearly'      # Annual compensation (our target)
]

# Create a new dataframe with only the selected features
survey_selected = survey[selected_features].copy()
# Show dimensions of our new dataframe
print(f"Selected dataframe shape: {survey_selected.shape}")


# print(df.columns)

# Check data availability for each selected feature
missing_values = survey_selected.isnull().sum()
missing_percentages = (missing_values / len(survey_selected)) * 100

missing_data = pd.DataFrame({
    'Missing Values': missing_values,
    'Valid Values': len(survey_selected) - missing_values,
    'Percentage Missing': missing_percentages
})

print("\nData availability for selected features:")
print(missing_data.sort_values('Percentage Missing', ascending=False))

# Visualize missing values
plt.figure(figsize=(12, 6))
plt.bar(missing_data.index, missing_data['Percentage Missing'])
plt.xticks(rotation=90)
plt.title('Percentage of Missing Values by Feature')
plt.xlabel('Features')
plt.ylabel('Percentage Missing (%)')
plt.tight_layout()
plt.show()

# Clean data - remove rows with missing target values
survey_clean = survey_selected.dropna(subset=['ConvertedCompYearly']).copy()
print(f"Shape after removing rows with missing target values: {survey_clean.shape}")

# Basic statistics for our target variable
print("\nBasic statistics for annual compensation:")
print(survey_clean['ConvertedCompYearly'].describe())

# Calculate the median income
income_median = survey_clean['ConvertedCompYearly'].median()
print(f"Median annual compensation: ${income_median:,.2f}")

# Create high/low income category
survey_clean.loc[:, 'HighIncome'] = survey_clean['ConvertedCompYearly'].apply(lambda x: 1 if x > income_median else 0)

# Convert 'YearsCodePro' to numeric (handle string ranges like "Less than 1 year")
def convert_years_code_pro(value):
    if pd.isnull(value):
        return None
    if value == "Less than 1 year":
        return 0.5
    elif value == "More than 50 years":
        return 51
    try:
        return float(value)
    except ValueError:
        return None

# Apply conversion
survey_clean["YearsCodeProNumeric"] = survey_clean["YearsCodePro"].apply(convert_years_code_pro)

# Drop rows with missing or non-convertible values
survey_clean.dropna(subset=["YearsCodeProNumeric"], inplace=True)

# Redefine numerical features
numerical_features = ['YearsCodeProNumeric', 'ConvertedCompYearly']

# Compute and display stats
df_numeric = survey_clean[numerical_features].dropna()
desc_stats = df_numeric.describe()

for column in numerical_features:
    print(f"\n--- {column} ---")
    print(f"Count: {desc_stats.loc['count', column]:.0f}")
    print(f"Mean: {desc_stats.loc['mean', column]:,.2f}")
    print(f"Standard Deviation: {desc_stats.loc['std', column]:,.2f}")
    print(f"Min: {desc_stats.loc['min', column]:,.2f}")
    print(f"25%: {desc_stats.loc['25%', column]:,.2f}")
    print(f"Median (50%): {desc_stats.loc['50%', column]:,.2f}")
    print(f"75%: {desc_stats.loc['75%', column]:,.2f}")
    print(f"Max: {desc_stats.loc['max', column]:,.2f}")


plt.figure(figsize=(10, 6))
sns.boxplot(x=survey_clean["ConvertedCompYearly"])
plt.title("Boxplot of Annual Compensation (USD)")
plt.xlabel("Annual Income (USD)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.histplot(survey_clean["YearsCodeProNumeric"], bins=30, kde=True)
plt.title("Distribution of Professional Coding Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Number of Respondents")
plt.tight_layout()
plt.show()


# 3. Country distribution (pie chart)
top_n_countries = 5  # Show top 5 countries
country_counts = survey_clean['Country'].value_counts()
top_countries = country_counts.nlargest(top_n_countries)
other_countries = pd.Series({'Other': country_counts.iloc[top_n_countries:].sum()})
countries_to_plot = pd.concat([top_countries, other_countries])

plt.figure(figsize=(10, 7))
plt.pie(countries_to_plot, labels=countries_to_plot.index, 
        autopct='%1.1f%%', colors=sns.color_palette('pastel', len(countries_to_plot)),
        startangle=90, explode=[0.05]*len(countries_to_plot))
plt.title(f'Distribution of Developers by Country (Top {top_n_countries})')
plt.axis('equal')
plt.tight_layout()
plt.show()

# Visualize the distribution of income (excluding extreme outliers)
plt.figure(figsize=(12, 6))
# Filter out extreme outliers for better visualization
income_filtered = survey_clean['ConvertedCompYearly'][survey_clean['ConvertedCompYearly'] < survey_clean['ConvertedCompYearly'].quantile(0.99)]
sns.histplot(income_filtered, kde=True)
plt.title('Distribution of Annual Compensation (excluding top 1%)')
plt.xlabel('Annual Compensation (USD)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# Convert YearsCodePro to numeric
survey_clean['YearsCodeProNumeric'] = survey_clean['YearsCodePro'].replace('Less than 1 year', '0.5')
survey_clean['YearsCodeProNumeric'] = survey_clean['YearsCodeProNumeric'].replace('More than 50 years', '51')
survey_clean['YearsCodeProNumeric'] = pd.to_numeric(survey_clean['YearsCodeProNumeric'], errors='coerce')

# Country and Income
# Get the top 10 countries by count
top_countries = survey_clean['Country'].value_counts().nlargest(10).index


# Create a simplified country feature for later modeling
survey_clean.loc[:, 'Country_Simplified'] = survey_clean['Country'].apply(
    lambda x: x if x in top_countries else 'Other')

# Experience and Income
# Group by years of professional experience and calculate median income
years_income = survey_clean.groupby('YearsCodeProNumeric')['ConvertedCompYearly'].median().reset_index()
years_income = years_income[years_income['YearsCodeProNumeric'] <= 30]  # Limit to 30 years for better visualization

plt.figure(figsize=(12, 6))
plt.plot(years_income['YearsCodeProNumeric'], years_income['ConvertedCompYearly'], marker='o')
plt.title('Median Annual Compensation by Years of Professional Coding Experience')
plt.xlabel('Years of Professional Coding Experience')
plt.ylabel('Median Annual Compensation (USD)')
plt.grid(True)
plt.tight_layout()
plt.show()

def explode_column(df, column_name):
    # Create a copy of the dataframe with only the relevant columns
    temp_df = df[['ConvertedCompYearly', 'HighIncome', column_name]].copy()
    # Filter out null values
    temp_df = temp_df[temp_df[column_name].notnull()]
    # Split the column and explode
    temp_df[column_name] = temp_df[column_name].str.split(';')
    exploded_df = temp_df.explode(column_name)
    # Remove leading/trailing spaces
    exploded_df[column_name] = exploded_df[column_name].str.strip()
    return exploded_df

# Developer types and income
dev_type_df = explode_column(survey_clean, 'DevType')
top_dev_types = dev_type_df['DevType'].value_counts().nlargest(8).index
top_dev_type_df = dev_type_df[dev_type_df['DevType'].isin(top_dev_types)]

plt.figure(figsize=(14, 8))
sns.boxplot(x='DevType', y='ConvertedCompYearly', data=top_dev_type_df)
plt.xticks(rotation=45, ha='right')
plt.title('Annual Compensation by Developer Type (Top 8)')
plt.ylabel('Annual Compensation (USD)')
plt.tight_layout()
plt.show()

# Data preprocessing for machine learning
print("Preparing data for machine learning models...")

# Select features for modeling
model_features = [
    'Country_Simplified',    # Simplified country categories
    'YearsCodeProNumeric',   # Professional coding experience
    'EdLevel',               # Education level
    'RemoteWork',            # Remote work status
    'OrgSize',               # Organization size
    'Employment',            # Employment type  
    'HighIncome'             # Target variable (binary)
]

# Create the model dataset
model_data = survey_clean[model_features].copy()

# Handle missing values
print("\nHandling missing values...")
print("Missing values before imputation:")
print(model_data.isnull().sum())

# For numeric variables, use median
numeric_cols = ['YearsCodeProNumeric']
for col in numeric_cols:
    if model_data[col].isnull().any():
        median_value = model_data[col].median()
        model_data[col] = model_data[col].fillna(median_value)  # Changed method

# For categorical variables, use mode (most frequent value)
cat_cols = ['Country_Simplified', 'EdLevel', 'RemoteWork', 'OrgSize', 'Employment']
for col in cat_cols:
    if model_data[col].isnull().any():
        mode_value = model_data[col].mode()[0]
        model_data[col] = model_data[col].fillna(mode_value)  # Changed method

print("\nMissing values after imputation:")
print(model_data.isnull().sum())

# Encode categorical variables
model_data_encoded = pd.get_dummies(model_data, columns=cat_cols, drop_first=True)

print(f"\nShape after encoding: {model_data_encoded.shape}")
print(f"Number of features after encoding: {len(model_data_encoded.columns) - 1}")  # -1 for target variable

# Split into features and target
X = model_data_encoded.drop('HighIncome', axis=1)
y = model_data_encoded['HighIncome']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Scale numeric features
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])



print("\nData preprocessing complete!")

# ---------- OUTLIER IDENTIFICATION USING BOX PLOT ----------
# Identify outliers in income using a box plot
plt.figure(figsize=(12, 6))
sns.boxplot(y=survey_clean['ConvertedCompYearly'])
plt.title('Box Plot of Developer Annual Compensation')
plt.ylabel('Annual Compensation (USD)')
plt.tight_layout()
plt.show()

# Log transform for better visualization (handles extreme outliers)
plt.figure(figsize=(12, 6))
sns.boxplot(y=np.log1p(survey_clean['ConvertedCompYearly']))
plt.title('Box Plot of Log-Transformed Developer Annual Compensation')
plt.ylabel('Log Annual Compensation')
plt.tight_layout()
plt.show()

# ---------- DISTRIBUTION VISUALIZATION USING HISTOGRAM ----------
# Income distribution histogram
plt.figure(figsize=(12, 6))
plt.hist(survey_clean['ConvertedCompYearly'][survey_clean['ConvertedCompYearly'] < survey_clean['ConvertedCompYearly'].quantile(0.99)], 
         bins=50, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Distribution of Annual Compensation (excluding top 1%)')
plt.xlabel('Annual Compensation (USD)')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.75)
plt.tight_layout()
plt.show()

# ---------- RELATIONSHIP BETWEEN TWO FEATURES USING SCATTER PLOT ----------
# Scatter plot: Experience vs Income
plt.figure(figsize=(10, 6))
plt.scatter(survey_clean['YearsCodeProNumeric'], 
            survey_clean['ConvertedCompYearly'], 
            alpha=0.5, color='blue')
plt.title('Relationship Between Professional Experience and Annual Compensation')
plt.xlabel('Years of Professional Coding Experience')
plt.ylabel('Annual Compensation (USD)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ---------- RELATIONSHIP AMONG THREE FEATURES USING SCATTER PLOT ----------
# Scatter plot with hue showing three variables
plt.figure(figsize=(12, 8))
scatter = plt.scatter(survey_clean['YearsCodeProNumeric'], 
                      survey_clean['ConvertedCompYearly'], 
                      c=survey_clean['HighIncome'], 
                      cmap='coolwarm', 
                      alpha=0.6, 
                      s=50)
plt.colorbar(scatter, label='High Income (1) vs Low Income (0)')
plt.title('Professional Experience vs Compensation, Colored by Income Level')
plt.xlabel('Years of Professional Coding Experience')
plt.ylabel('Annual Compensation (USD)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Another three-feature visualization using Remote Work
if 'RemoteWork' in survey_clean.columns:
    plt.figure(figsize=(12, 8))
    remote_categories = survey_clean['RemoteWork'].unique()
    
    for category in remote_categories:
        subset = survey_clean[survey_clean['RemoteWork'] == category]
        plt.scatter(subset['YearsCodeProNumeric'],
                   subset['ConvertedCompYearly'],
                   label=category,
                   alpha=0.6)
    
    plt.title('Experience vs Income by Remote Work Status')
    plt.xlabel('Years of Professional Coding Experience')
    plt.ylabel('Annual Compensation (USD)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Group by years of experience and calculate median income
years_income = survey_clean.groupby('YearsCodeProNumeric')['ConvertedCompYearly'].median().reset_index()
years_income = years_income[years_income['YearsCodeProNumeric'] <= 30]  # Limit for readability

plt.figure(figsize=(12, 6))
plt.plot(years_income['YearsCodeProNumeric'], years_income['ConvertedCompYearly'], marker='o')
plt.title('Median Annual Compensation by Years of Professional Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Median Annual Compensation (USD)')
plt.grid(True)
plt.tight_layout()
plt.show()


# Helper function to explode multi-select DevType column
def explode_column(df, column_name):
    temp_df = df[['ConvertedCompYearly', 'HighIncome', column_name]].copy()
    temp_df = temp_df[temp_df[column_name].notnull()]
    temp_df[column_name] = temp_df[column_name].str.split(';')
    exploded_df = temp_df.explode(column_name)
    exploded_df[column_name] = exploded_df[column_name].str.strip()
    return exploded_df

# Process and filter top developer types
dev_type_df = explode_column(survey_clean, 'DevType')
top_dev_types = dev_type_df['DevType'].value_counts().nlargest(8).index
top_dev_type_df = dev_type_df[dev_type_df['DevType'].isin(top_dev_types)]

# Boxplot of income by developer type
plt.figure(figsize=(14, 8))
sns.boxplot(x='DevType', y='ConvertedCompYearly', data=top_dev_type_df)
plt.xticks(rotation=45, ha='right')
plt.title('Annual Compensation by Developer Type (Top 8)')
plt.ylabel('Annual Compensation (USD)')
plt.tight_layout()
plt.show()



warnings.filterwarnings('ignore')

# Set visualization style
sns.set(style='whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

print("Enhanced Cluster Analysis")
print("------------------------")


X_cluster = model_data_encoded.drop('HighIncome', axis=1).copy()

print(f"Data shape for clustering: {X_cluster.shape}")

# Before clustering, we need to scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# ---------------------------------------------------
# 1. DETERMINING THE OPTIMAL NUMBER OF CLUSTERS
# ---------------------------------------------------

print("\n1. Determining the Optimal Number of Clusters")
print("-------------------------------------------")

# 1.1 ELBOW METHOD
print("\n1.1 Elbow Method for K-Means")

# Initialize lists to store results
inertia_values = []
K_range = range(2, 15)

# Calculate inertia for different numbers of clusters
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)
# Plot the Elbow Method result
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertia_values, 'bx-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.title('Elbow Method for Optimal k in K-Means Clustering')
plt.grid(True)
plt.tight_layout()
plt.show()

# Use YellowBrick's KElbowVisualizer for a more automated approach
plt.figure(figsize=(10, 6))
visualizer = KElbowVisualizer(KMeans(random_state=42, n_init=10), k=(2, 15), timings=False)
visualizer.fit(X_scaled)
visualizer.show()

# Determine the optimal k from the elbow method
elbow_k = visualizer.elbow_value_ if visualizer.elbow_value_ is not None else None
print(f"Optimal number of clusters according to the elbow method: {elbow_k}")

# 1.2 SILHOUETTE METHOD
print("\n1.2 Silhouette Analysis")

# Calculate silhouette scores for different numbers of clusters
silhouette_scores = []
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
    silhouette_scores.append(silhouette_avg)
    print(f"For n_clusters = {k}, the silhouette score is {silhouette_avg:.4f}")

# Plot silhouette scores
plt.figure(figsize=(10, 6))
plt.plot(K_range, silhouette_scores, 'bx-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis for Optimal k')
plt.grid(True)
plt.tight_layout()
plt.show()

# Find the k with the highest silhouette score
best_k_silhouette = K_range[np.argmax(silhouette_scores)]
print(f"Optimal number of clusters according to silhouette score: {best_k_silhouette}")

# Detailed silhouette analysis for the optimal k
plt.figure(figsize=(12, 8))
visualizer = SilhouetteVisualizer(KMeans(n_clusters=best_k_silhouette, random_state=42, n_init=10))
visualizer.fit(X_scaled)
visualizer.show()



# 1.4 DECIDING ON THE FINAL NUMBER OF CLUSTERS
if elbow_k is not None and elbow_k == best_k_silhouette:
    optimal_k = elbow_k
    print(f"\nBoth methods agree on k = {optimal_k} as the optimal number of clusters")
else:
    # If they disagree, prefer silhouette score as it's more reliable
    optimal_k = best_k_silhouette
    print(f"\nMethods disagree on optimal k. Choosing k = {optimal_k} based on silhouette score")

# ---------------------------------------------------
# 2. K-MEANS CLUSTERING IMPLEMENTATION
# ---------------------------------------------------

print("\n2. K-Means Clustering Implementation")
print("----------------------------------")

# Set parameters for K-Means
kmeans_params = {
    'n_clusters': optimal_k,
    'init': 'k-means++',  # Initialization method (k-means++ is better than random)
    'n_init': 10,         # Number of times the algorithm will run with different centroid seeds
    'max_iter': 300,      # Maximum number of iterations for a single run
    'tol': 1e-4,          # Tolerance for declaring convergence
    'random_state': 42    # For reproducibility
}

# Describe parameter settings
print("\nK-Means Parameters:")
for param, value in kmeans_params.items():
    print(f"  - {param}: {value}")

# Explain the parameters
print("\nParameter Explanation:")
print("  - n_clusters: Number of clusters to form")
print("  - init: 'k-means++' initialization selects initial cluster centers to speed up convergence")
print("  - n_init: The algorithm runs multiple times with different centroid seeds")
print("  - max_iter: Maximum number of iterations for each run")
print("  - tol: Convergence criterion (iterations stop when centroid movement is below this threshold)")

# Initialize and fit the K-Means model
kmeans = KMeans(**kmeans_params)
cluster_labels = kmeans.fit_predict(X_scaled)

# Add the cluster labels to our original data
model_data['KMeans_Cluster'] = cluster_labels

# Visualize the clusters using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Plot the clusters
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.5)
plt.colorbar(scatter, label='Cluster')
plt.title(f'K-Means Clusters Visualization with PCA (k={optimal_k})')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')

# Add centroids
centroids_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], marker='X', s=200, c='red', label='Centroids')
plt.legend()
plt.tight_layout()
plt.show()

# Cluster sizes
cluster_sizes = model_data['KMeans_Cluster'].value_counts().sort_index()
print("\nK-Means cluster sizes:")
print(cluster_sizes)

# Visualize cluster sizes
plt.figure(figsize=(10, 6))
cluster_sizes.plot(kind='bar')
plt.title('Number of Samples in Each K-Means Cluster')
plt.xlabel('Cluster')
plt.ylabel('Number of Samples')
plt.tight_layout()
plt.show()

# ---------------------------------------------------
# 3. HIERARCHICAL CLUSTERING
# ---------------------------------------------------

print("\n3. Hierarchical Clustering")
print("------------------------")

sample_size = min(5000, X_scaled.shape[0])  # Limit to 5000 samples for dendrogram
if X_scaled.shape[0] > sample_size:
    indices = np.random.choice(X_scaled.shape[0], size=sample_size, replace=False)
    X_sample = X_scaled[indices]
    print(f"Using a random sample of {sample_size} data points for hierarchical clustering")
else:
    X_sample = X_scaled
    print(f"Using all {X_sample.shape[0]} data points for hierarchical clustering")

# Compute the linkage matrix for the dendrogram
print("\nComputing linkage matrix for the dendrogram...")

# Use different linkage methods
linkage_methods = ['ward', 'complete', 'average']
plt.figure(figsize=(18, 12))

for i, method in enumerate(linkage_methods):
    plt.subplot(1, 3, i+1)
    Z = linkage(X_sample, method=method)
    dendrogram(Z, truncate_mode='level', p=5)  # Truncate to make it readable
    plt.title(f'Hierarchical Clustering Dendrogram\nMethod: {method}')
    plt.xlabel('Sample index or Cluster size')
    plt.ylabel('Distance')
    
plt.tight_layout()
plt.show()

# Implement Agglomerative Clustering with the optimal number of clusters
print("\nImplementing Agglomerative Clustering...")

# Parameters for hierarchical clustering
hierarchical_params = {
    'n_clusters': optimal_k,
    'affinity': 'euclidean',  # Distance metric
    'linkage': 'ward'         # Linkage criterion
}

# Describe parameter settings
print("\nHierarchical Clustering Parameters:")
for param, value in hierarchical_params.items():
    print(f"  - {param}: {value}")

# Explain the parameters
print("\nParameter Explanation:")
print("  - n_clusters: Number of clusters to form")
print("  - affinity: Metric used to compute the distance between data points")
print("  - linkage: Determines which distance to use between sets of observations:")
print("      * 'ward': Minimizes the variance within clusters")
print("      * 'complete': Uses maximum distances between all observations")
print("      * 'average': Uses average distances between all observations")

# Implement hierarchical clustering
hierarchical = AgglomerativeClustering(**hierarchical_params)
hierarchical_labels = hierarchical.fit_predict(X_scaled)

# Add the hierarchical clustering labels to our data
model_data['Hierarchical_Cluster'] = hierarchical_labels

# Visualize the hierarchical clusters using PCA
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=hierarchical_labels, cmap='plasma', alpha=0.5)
plt.colorbar(scatter, label='Cluster')
plt.title(f'Hierarchical Clustering Visualization with PCA (k={optimal_k})')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.tight_layout()
plt.show()

# Hierarchical cluster sizes
hierarchical_sizes = model_data['Hierarchical_Cluster'].value_counts().sort_index()
print("\nHierarchical clustering cluster sizes:")
print(hierarchical_sizes)

# Visualize hierarchical cluster sizes
plt.figure(figsize=(10, 6))
hierarchical_sizes.plot(kind='bar')
plt.title('Number of Samples in Each Hierarchical Cluster')
plt.xlabel('Cluster')
plt.ylabel('Number of Samples')
plt.tight_layout()
plt.show()

# ---------------------------------------------------
# 4. COMPARISON OF CLUSTERING METHODS
# ---------------------------------------------------

print("\n4. Comparison of Clustering Methods")
print("--------------------------------")

# Compare cluster assignments between K-Means and Hierarchical
comparison = pd.crosstab(model_data['KMeans_Cluster'], model_data['Hierarchical_Cluster'])
print("\nCross-tabulation of K-Means vs Hierarchical cluster assignments:")
print(comparison)

# Visualize the comparison
plt.figure(figsize=(12, 8))
sns.heatmap(comparison, annot=True, cmap='YlGnBu', fmt='d')
plt.title('Comparison of K-Means and Hierarchical Clustering Assignments')
plt.xlabel('Hierarchical Cluster')
plt.ylabel('K-Means Cluster')
plt.tight_layout()
plt.show()

# Calculate agreement percentage
total_agreement = sum(comparison.values.diagonal())
agreement_percentage = (total_agreement / model_data.shape[0]) * 100
print(f"\nPercentage of samples where K-Means and Hierarchical clustering agree: {agreement_percentage:.2f}%")

# ---------------------------------------------------
# 5. CLUSTER INTERPRETATION
# ---------------------------------------------------

print("\n5. Cluster Interpretation")
print("----------------------")

print("\nInterpreting K-Means clusters...")

# Calculate statistics for each feature across clusters
original_numeric_cols = ['YearsCodeProNumeric']  # Add other numeric columns if available
cluster_stats_numeric = model_data.groupby('KMeans_Cluster')[original_numeric_cols].agg(['mean', 'median', 'std'])
print("\nNumeric feature statistics by cluster:")
print(cluster_stats_numeric)

# Analyze income distribution across clusters
high_income_by_cluster = model_data.groupby('KMeans_Cluster')['HighIncome'].mean()
print("\nProportion of high-income developers in each cluster:")
print(high_income_by_cluster)

# Visualize high income proportion by cluster
plt.figure(figsize=(10, 6))
high_income_by_cluster.plot(kind='bar')
plt.title('Proportion of High-Income Developers by Cluster')
plt.xlabel('Cluster')
plt.ylabel('Proportion with High Income')
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# Analyze categorical features across clusters
# Identify categorical features in the original data
categorical_features = ['Country_Simplified', 'EdLevel', 'RemoteWork', 'OrgSize', 'Employment']

# Ensure One-Hot Encoding for 'Country_Simplified' 
if "Country_Simplified" in model_data.columns:
    model_data = pd.get_dummies(model_data, columns=["Country_Simplified"], drop_first=False)
    print("One-Hot Encoding re-applied for Country_Simplified.")

print("Rechecking One-Hot Encoded Columns:")
print([col for col in model_data.columns if 'Country_Simplified' in col])



# For each categorical feature, analyze distribution across clusters
for feature in categorical_features:
    # Get prefix columns related to this feature
    prefix_cols = [col for col in X_cluster.columns if col.startswith(feature)]
    
    if not prefix_cols:
        continue
        
    print(f"\nAnalyzing {feature} distribution across clusters:")

    # Get means for each dummy variable by cluster
    # Ensure only existing one-hot encoded columns are selected before grouping
    existing_cols = [col for col in prefix_cols if col in model_data.columns]

    if existing_cols:
        feature_by_cluster = model_data.groupby('KMeans_Cluster')[existing_cols].mean()
        print("Grouping by cluster was successful.")
    else:
        print("No matching categorical columns found for grouping. Check encoding step.")
        feature_by_cluster = None

warnings.filterwarnings('ignore')

# Set visualization style
sns.set(style='whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

print("Enhanced Machine Learning Models Evaluation")
print("=========================================")

# Define a function to evaluate models
def evaluate_model(model, X_train, y_train, X_test, y_test, model_name):
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # Generate classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Save ROC curve data if model supports probability prediction
    roc_data = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        roc_data = {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Print results
    print(f"\n{model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    return model, accuracy, report, cm, roc_data

# Store all model results for comparison
all_models_results = {}

#-----------------------------------------------
# 1. k-Nearest Neighbors Implementation
#-----------------------------------------------
print("\n1. k-Nearest Neighbors Model")
print("---------------------------")

# Base KNN model
print("Training base KNN model...")
knn = KNeighborsClassifier()
knn_model, knn_accuracy, knn_report, knn_cm, knn_roc = evaluate_model(
    knn, X_train, y_train, X_test, y_test, "K-Nearest Neighbors (Default)"
)
all_models_results["KNN (Default)"] = {
    "model": knn_model, 
    "accuracy": knn_accuracy, 
    "report": knn_report, 
    "cm": knn_cm, 
    "roc": knn_roc
}

# Hyperparameter tuning for KNN
print("\nPerforming hyperparameter tuning for KNN...")
knn_param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 13, 15],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]  # p=1 for Manhattan, p=2 for Euclidean
}

knn_grid = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
knn_grid.fit(X_train, y_train)

print(f"Best KNN parameters: {knn_grid.best_params_}")
print(f"Best KNN cross-validation score: {knn_grid.best_score_:.4f}")

# Evaluate tuned KNN model
best_knn = knn_grid.best_estimator_
tuned_knn_model, tuned_knn_accuracy, tuned_knn_report, tuned_knn_cm, tuned_knn_roc = evaluate_model(
    best_knn, X_train, y_train, X_test, y_test, "Tuned K-Nearest Neighbors"
)
all_models_results["Tuned KNN"] = {
    "model": tuned_knn_model, 
    "accuracy": tuned_knn_accuracy, 
    "report": tuned_knn_report, 
    "cm": tuned_knn_cm, 
    "roc": tuned_knn_roc
}

ConfusionMatrixDisplay.from_estimator(tuned_knn_model, X_test, y_test, cmap='Blues')
plt.title('Confusion Matrix - Tuned K-Nearest Neighbors')
plt.tight_layout()
plt.show()


#-----------------------------------------------
# 2. Decision Tree Implementation
#-----------------------------------------------
print("\n2. Decision Tree Model")
print("---------------------")

# Base Decision Tree model
print("Training base Decision Tree model...")
dt = DecisionTreeClassifier(random_state=42)
dt_model, dt_accuracy, dt_report, dt_cm, dt_roc = evaluate_model(
    dt, X_train, y_train, X_test, y_test, "Decision Tree (Default)"
)
all_models_results["Decision Tree (Default)"] = {
    "model": dt_model, 
    "accuracy": dt_accuracy, 
    "report": dt_report, 
    "cm": dt_cm, 
    "roc": dt_roc
}

# Visualize the decision tree (limited depth for visibility)
plt.figure(figsize=(20, 10))
plot_tree(dt_model, max_depth=3, feature_names=X_train.columns, class_names=['Low Income', 'High Income'], 
          filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree Visualization (Limited to Depth 3)')
plt.tight_layout()
plt.show()

# Hyperparameter tuning for Decision Tree
print("\nPerforming hyperparameter tuning for Decision Tree...")
dt_param_grid = {
    'max_depth': [None, 5, 10, 15, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}

dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
dt_grid.fit(X_train, y_train)

print(f"Best Decision Tree parameters: {dt_grid.best_params_}")
print(f"Best Decision Tree cross-validation score: {dt_grid.best_score_:.4f}")

# Evaluate tuned Decision Tree model
best_dt = dt_grid.best_estimator_
tuned_dt_model, tuned_dt_accuracy, tuned_dt_report, tuned_dt_cm, tuned_dt_roc = evaluate_model(
    best_dt, X_train, y_train, X_test, y_test, "Tuned Decision Tree"
)
all_models_results["Tuned Decision Tree"] = {
    "model": tuned_dt_model, 
    "accuracy": tuned_dt_accuracy, 
    "report": tuned_dt_report, 
    "cm": tuned_dt_cm, 
    "roc": tuned_dt_roc
}

ConfusionMatrixDisplay.from_estimator(tuned_dt_model, X_test, y_test, cmap='Blues')
plt.title('Confusion Matrix - Tuned Decision Tree')
plt.tight_layout()
plt.show()


#-----------------------------------------------
# 3. Logistic Regression Implementation
#-----------------------------------------------
print("\n3. Logistic Regression Model")
print("--------------------------")

# Base Logistic Regression model
print("Training base Logistic Regression model...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr_model, lr_accuracy, lr_report, lr_cm, lr_roc = evaluate_model(
    lr, X_train, y_train, X_test, y_test, "Logistic Regression (Default)"
)
all_models_results["Logistic Regression (Default)"] = {
    "model": lr_model, 
    "accuracy": lr_accuracy, 
    "report": lr_report, 
    "cm": lr_cm, 
    "roc": lr_roc
}

# Hyperparameter tuning for Logistic Regression
print("\nPerforming hyperparameter tuning for Logistic Regression...")
lr_param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'solver': ['liblinear', 'saga'],
    'penalty': ['l1', 'l2']
}

lr_grid = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42), lr_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
lr_grid.fit(X_train, y_train)

print(f"Best Logistic Regression parameters: {lr_grid.best_params_}")
print(f"Best Logistic Regression cross-validation score: {lr_grid.best_score_:.4f}")

# Evaluate tuned Logistic Regression model
best_lr = lr_grid.best_estimator_
tuned_lr_model, tuned_lr_accuracy, tuned_lr_report, tuned_lr_cm, tuned_lr_roc = evaluate_model(
    best_lr, X_train, y_train, X_test, y_test, "Tuned Logistic Regression"
)
all_models_results["Tuned Logistic Regression"] = {
    "model": tuned_lr_model, 
    "accuracy": tuned_lr_accuracy, 
    "report": tuned_lr_report, 
    "cm": tuned_lr_cm, 
    "roc": tuned_lr_roc
}

from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_estimator(tuned_lr_model, X_test, y_test, cmap='Blues')
plt.title('Confusion Matrix - Tuned Logistic Regression')
plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt


model_names = ['KNN', 'Decision Tree', 'Logistic Regression']
tuned_accuracies = [0.7667, 0.7680, 0.7871]

plt.figure(figsize=(10, 6))
bars = plt.bar(model_names, tuned_accuracies, color='skyblue')
plt.ylim(0.7, 0.8)
plt.title('Tuned Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.xlabel('Model')
for bar, acc in zip(bars, tuned_accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
             f'{acc:.4f}', ha='center', va='bottom')
plt.tight_layout()
plt.show()


#-----------------------------------------------
# 4. Ensemble Methods Implementation
#-----------------------------------------------
print("\n4. Ensemble Methods")
print("-----------------")

# Store the base models
base_models = [
    ('knn', best_knn),
    ('dt', best_dt),
    ('lr', best_lr)
]

print("\nImplementing ensemble methods using the tuned base models...")

# 4.1 Voting Classifier
print("\n4.1 Voting Classifier")
print("-------------------")

# Hard voting
voting_hard = VotingClassifier(estimators=base_models, voting='hard')
voting_hard_model, voting_hard_accuracy, voting_hard_report, voting_hard_cm, voting_hard_roc = evaluate_model(
    voting_hard, X_train, y_train, X_test, y_test, "Hard Voting Classifier"
)
all_models_results["Hard Voting Classifier"] = {
    "model": voting_hard_model, 
    "accuracy": voting_hard_accuracy, 
    "report": voting_hard_report, 
    "cm": voting_hard_cm, 
    "roc": voting_hard_roc
}

# Soft voting (if all models support predict_proba)
if all(hasattr(model, 'predict_proba') for _, model in base_models):
    voting_soft = VotingClassifier(estimators=base_models, voting='soft')
    voting_soft_model, voting_soft_accuracy, voting_soft_report, voting_soft_cm, voting_soft_roc = evaluate_model(
        voting_soft, X_train, y_train, X_test, y_test, "Soft Voting Classifier"
    )
    all_models_results["Soft Voting Classifier"] = {
        "model": voting_soft_model, 
        "accuracy": voting_soft_accuracy, 
        "report": voting_soft_report, 
        "cm": voting_soft_cm, 
        "roc": voting_soft_roc
    }

# 4.2 Bagging
print("\n4.2 Bagging (Bootstrap Aggregating)")
print("--------------------------------")

# Bagging with Decision Tree
bagging_dt = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(**dt_grid.best_params_, random_state=42),
    n_estimators=100,
    random_state=42
)
bagging_dt_model, bagging_dt_accuracy, bagging_dt_report, bagging_dt_cm, bagging_dt_roc = evaluate_model(
    bagging_dt, X_train, y_train, X_test, y_test, "Bagging with Decision Tree"
)
all_models_results["Bagging with Decision Tree"] = {
    "model": bagging_dt_model, 
    "accuracy": bagging_dt_accuracy, 
    "report": bagging_dt_report, 
    "cm": bagging_dt_cm, 
    "roc": bagging_dt_roc
}

# 4.3 AdaBoost
print("\n4.3 AdaBoost (Adaptive Boosting)")
print("------------------------------")

# AdaBoost with Decision Tree
adaboost = AdaBoostClassifier(
    base_estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
    n_estimators=100,
    random_state=42
)
adaboost_model, adaboost_accuracy, adaboost_report, adaboost_cm, adaboost_roc = evaluate_model(
    adaboost, X_train, y_train, X_test, y_test, "AdaBoost with Decision Tree"
)
all_models_results["AdaBoost with Decision Tree"] = {
    "model": adaboost_model, 
    "accuracy": adaboost_accuracy, 
    "report": adaboost_report, 
    "cm": adaboost_cm, 
    "roc": adaboost_roc
}

#-----------------------------------------------
# 5. Combined ROC Curve Comparison
#-----------------------------------------------
print("\n5. Combined ROC Curve Comparison")
print("-----------------------------")

# Plot ROC curves for all models that support probability prediction
plt.figure(figsize=(12, 10))

# Plot diagonal reference line
plt.plot([0, 1], [0, 1], 'k--', label='Random Model')

# Colors for different model types
colors = {
    "base": "lightblue", 
    "tuned": "darkblue", 
    "ensemble": "red", 
    "bagging": "green", 
    "boosting": "purple"
}

for model_name, result in all_models_results.items():
    if result["roc"] is not None:
        fpr = result["roc"]["fpr"]
        tpr = result["roc"]["tpr"]
        auc_score = result["roc"]["auc"]
        
        # Determine line style based on model type
        if "Default" in model_name:
            color = colors["base"]
            linestyle = '--'
            linewidth = 1
        elif "Tuned" in model_name:
            color = colors["tuned"]
            linestyle = '-'
            linewidth = 2
        elif "Voting" in model_name:
            color = colors["ensemble"]
            linestyle = '-.'
            linewidth = 2
        elif "Bagging" in model_name:
            color = colors["bagging"]
            linestyle = '-'
            linewidth = 2
        elif "AdaBoost" in model_name:
            color = colors["boosting"]
            linestyle = '-'
            linewidth = 2
        else:
            color = 'black'
            linestyle = '-'
            linewidth = 1
        
        plt.plot(fpr, tpr, 
                 label=f'{model_name} (AUC = {auc_score:.3f})',
                 color=color, linestyle=linestyle, linewidth=linewidth)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison for All Models')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#-----------------------------------------------
# 6. Classification Report Comparison
#-----------------------------------------------
print("\n6. Classification Report Comparison")
print("--------------------------------")

# Create a DataFrame for comparison of classification metrics
comparison_metrics = []

for model_name, result in all_models_results.items():
    report = result["report"]
    
    # Extract metrics for both classes
    metrics = {
        'Model': model_name,
        'Accuracy': result["accuracy"],
        'Precision (Class 0)': report['0']['precision'],
        'Recall (Class 0)': report['0']['recall'],
        'F1-score (Class 0)': report['0']['f1-score'],
        'Precision (Class 1)': report['1']['precision'],
        'Recall (Class 1)': report['1']['recall'],
        'F1-score (Class 1)': report['1']['f1-score'],
        'Macro Avg Precision': report['macro avg']['precision'],
        'Macro Avg Recall': report['macro avg']['recall'],
        'Macro Avg F1-score': report['macro avg']['f1-score'],
        'Weighted Avg F1-score': report['weighted avg']['f1-score']
    }
    
    # Add AUC score if available
    if result["roc"] is not None:
        metrics['AUC'] = result["roc"]["auc"]
    
    comparison_metrics.append(metrics)

# Create DataFrame and sort by accuracy
metrics_df = pd.DataFrame(comparison_metrics)
metrics_df = metrics_df.sort_values('Accuracy', ascending=False)

# Display the comprehensive comparison
print("\nComprehensive Model Performance Comparison:")
print(metrics_df)

# Create a heatmap of the most important metrics
plt.figure(figsize=(14, 10))
metrics_heatmap = metrics_df[['Model', 'Accuracy', 'Macro Avg F1-score', 'Weighted Avg F1-score', 'AUC']]
metrics_heatmap = metrics_heatmap.set_index('Model')

sns.heatmap(metrics_heatmap, annot=True, cmap='YlGnBu', fmt='.3f')
plt.title('Performance Metrics Comparison Across Models')
plt.tight_layout()
plt.show()

#-----------------------------------------------
# 7. Summary and Conclusions
#-----------------------------------------------
print("\n7. Summary and Conclusions")
print("------------------------")

# Identify overall best model
best_model_idx = metrics_df['Accuracy'].idxmax()
best_model = metrics_df.loc[best_model_idx]
print(f"Best Overall Model: {best_model['Model']}")
print(f"  - Accuracy: {best_model['Accuracy']:.4f}")
print(f"  - Macro Avg F1-score: {best_model['Macro Avg F1-score']:.4f}")
print(f"  - AUC: {best_model['AUC']:.4f}")

# Compare base vs. tuned models
base_models = [m for m in metrics_df['Model'] if '(Default)' in m]
tuned_models = [m.replace(' (Default)', '') for m in base_models]
tuned_models = [m for m in metrics_df['Model'] if m in ['Tuned KNN', 'Tuned Decision Tree', 'Tuned Logistic Regression']]

print("\nImpact of Hyperparameter Tuning:")
for base, tuned in zip(base_models, tuned_models):
    base_acc = metrics_df[metrics_df['Model'] == base]['Accuracy'].values[0]
    tuned_acc = metrics_df[metrics_df['Model'] == tuned]['Accuracy'].values[0]
    improvement = ((tuned_acc - base_acc) / base_acc) * 100
    print(f"  - {base} → {tuned}: {improvement:.2f}% improvement in accuracy")

# Compare individual models vs. ensemble methods
print("\nEffectiveness of Ensemble Methods:")
best_individual = metrics_df[metrics_df['Model'].isin(tuned_models)]['Accuracy'].max()
# Filter metrics_df to only include tuned models
filtered_df = metrics_df[metrics_df['Model'].isin(tuned_models)]

# Check if the DataFrame is empty before proceeding
if not filtered_df.empty and 'Accuracy' in filtered_df.columns and not filtered_df['Accuracy'].isnull().all():
    best_individual_idx = filtered_df['Accuracy'].idxmax()
    best_individual_name = filtered_df.loc[best_individual_idx, 'Model']
else:
    best_individual_name = "No valid model found"

print(f"Best Individual Model: {best_individual_name}")

ensemble_models = [m for m in metrics_df['Model'] if any(term in m for term in ['Voting', 'Bagging', 'AdaBoost'])]
for ensemble in ensemble_models:
    ensemble_acc = metrics_df[metrics_df['Model'] == ensemble]['Accuracy'].values[0]
    diff = ((ensemble_acc - best_individual) / best_individual) * 100
    print(f"  - {ensemble} vs. {best_individual_name}: {diff:.2f}% {'improvement' if diff > 0 else 'decline'}")

print("\nMachine learning evaluation complete!")

# Model Evaluation and Comparison


# Create a dataframe to store all evaluation metrics
eval_metrics = []

# Define models to evaluate (use the models we've already built)
models_to_evaluate = {
    'KNN': best_knn,
    'Decision Tree': best_dt,
    'Logistic Regression': best_lr,
    'Voting Classifier': voting_soft if 'voting_soft' in locals() else voting_hard,
    'Bagging': bagging_dt,
    'AdaBoost': adaboost
}

# Store ROC curve data for plotting
roc_data = {}

# Evaluate each model
for name, model in models_to_evaluate.items():
    # Predictions
    y_pred = model.predict(X_test)
    
    # Probability predictions (for ROC curve)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:,1]
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        roc_data[name] = {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}
    
    # Calculate metrics
    metrics = {
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'AUC': roc_auc if hasattr(model, "predict_proba") else None
    }
    
    # Append to metrics list
    eval_metrics.append(metrics)
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low Income', 'High Income'],
                yticklabels=['Low Income', 'High Income'])
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()
    
    # Print classification report
    print(f"\nClassification Report for {name}:")
    print(classification_report(y_test, y_pred))

# Create comparison dataframe
results_df = pd.DataFrame(eval_metrics)
results_df = results_df.sort_values('Accuracy', ascending=False)


# Plot ROC curves for comparison
plt.figure(figsize=(10, 8))
plt.plot([0, 1], [0, 1], 'k--', label='Random Model')

colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']
for i, (name, data) in enumerate(roc_data.items()):
    plt.plot(data['fpr'], data['tpr'], color=colors[i % len(colors)],
             label=f'{name} (AUC = {data["auc"]:.3f})')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Identify the best model
best_model_name = results_df.iloc[0]['Model']
best_accuracy = results_df.iloc[0]['Accuracy']
print(f"\nBest performing model: {best_model_name} with accuracy of {best_accuracy:.4f}")

# If we have AUC scores, find the best model by AUC
if 'AUC' in results_df.columns and not results_df['AUC'].isna().all():
    best_auc_model = results_df.loc[results_df['AUC'].idxmax()]
    print(f"Best model by AUC: {best_auc_model['Model']} with AUC of {best_auc_model['AUC']:.4f}")

# Analyze tradeoffs between precision and recall
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Recall', y='Precision', data=results_df, s=100)

# Add model names as labels
for i, row in results_df.iterrows():
    plt.annotate(row['Model'], (row['Recall'], row['Precision']), 
                 xytext=(5, 5), textcoords='offset points')

plt.title('Precision vs. Recall Tradeoff')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.grid(True)
plt.tight_layout()
plt.show()