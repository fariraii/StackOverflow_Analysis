# 📊 Developer Survey 2024 — Machine Learning & Clustering Analysis

This project analyzes the **Stack Overflow Annual Developer Survey 2024** dataset using **Python, Pandas, Scikit-learn, and Seaborn**.  
The goal is to explore **developer demographics, experience, and income**, and apply **machine learning** to predict high/low income groups while also uncovering hidden patterns through **clustering**.

---

## ✨ Key Features
- 🔎 **Exploratory Data Analysis (EDA)**
  - Missing value inspection
  - Compensation distribution
  - Country demographics
  - Experience vs. salary trends

- 📈 **Data Visualization**
  - Histograms, boxplots, scatterplots
  - Country distribution pie charts
  - Developer type vs compensation comparisons

- 🤖 **Machine Learning Models**
  - k-Nearest Neighbors (KNN)
  - Decision Trees
  - Logistic Regression
  - Hyperparameter tuning via GridSearchCV
  - Evaluation using accuracy, precision, recall, F1-score, ROC/AUC

- 🪢 **Clustering**
  - K-Means (Elbow & Silhouette methods for optimal k)
  - Hierarchical Clustering (Ward, Complete, Average linkage)
  - Cluster comparison & interpretation

- 🧪 **Ensemble Methods**
  - Voting Classifier (hard & soft voting)
  - Bagging with Decision Trees
  - AdaBoost

- 📊 **Model Evaluation**
  - Confusion matrices
  - ROC curve comparisons
  - Precision–Recall trade-offs
  - Heatmaps of metrics across models

---

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Libraries:**
  - pandas, numpy
  - matplotlib, seaborn
  - scikit-learn
  - yellowbrick (visualization for clustering)
  - scipy

---

## 📂 Project Structure
```
├── N1025050-code.txt            # Main Python script (rename to .py when running)
├── survey_results_public.csv    # Dataset (from Kaggle, not included in repo)
├── README.md                    # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/developer-survey-ml-analysis.git
cd developer-survey-ml-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

**requirements.txt** should include:
```
pandas
numpy
matplotlib
seaborn
scikit-learn
yellowbrick
scipy
```

### 3. Download the dataset
Get the dataset from Kaggle:  
➡️ [Stack Overflow Annual Developer Survey 2024](https://www.kaggle.com/)

Save it in the project folder as:
```
survey_results_public.csv
```

### 4. Run the script
```bash
python N1025050-code.py
```

---

## 📖 Analysis Highlights
- Median annual compensation calculated and used to create a **HighIncome** label.
- **Boxplots and scatterplots** reveal outliers and relationships.
- **K-Means and Hierarchical Clustering** show developer groupings by demographics and experience.
- **Tuned Logistic Regression** performed best with ~78% accuracy.
- Ensemble methods (Voting, Bagging, AdaBoost) explored for further performance improvements.

---

👤 **Author:** Farirai Charumbira  
📧 **Contact:** charumbirafarirai@gmail.com
