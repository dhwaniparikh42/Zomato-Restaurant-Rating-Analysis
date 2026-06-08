# Zomato Restaurant Rating Analysis

An end-to-end unsupervised data science project that merges, cleans, and analyzes Zomato restaurant data to identify key factors influencing customer ratings, supported by hypothesis testing and machine learning models for sentiment classification.

**Type:** Unsupervised EDA + ML  
**Contributor:** Dhwani Parikh (Individual)

---

## Problem Statement

Identify key factors that affect restaurant ratings and provide data-driven recommendations for both customers and restaurant owners.

---

## Project Structure

```
Zomato Project/
├── Zomato.ipynb                        # Main notebook (EDA + ML pipeline)
├── Zomato Restaurant reviews.csv       # Customer review dataset
├── Zomato Restaurant names and         # Restaurant metadata dataset
│   Metadata.csv
└── Zomato_Analysis_Ready_Dataset.csv   # Merged, cleaned output dataset
```

---

## Datasets

| Dataset                              | Key Columns                                                              |
|--------------------------------------|--------------------------------------------------------------------------|
| `Zomato Restaurant reviews.csv`      | `Restaurant`, `Reviewer`, `Review`, `Rating`, `Time`, `Pictures`        |
| `Zomato Restaurant names and Metadata.csv` | `Name`, `Links`, `Cost`, `Cuisines`, `Collections`, `Timings`   |
| `Zomato_Analysis_Ready_Dataset.csv`  | Merged output from both datasets (left join on `Restaurant`)             |

---

## Tech Stack

| Category        | Libraries / Tools                                         |
|-----------------|-----------------------------------------------------------|
| Data            | Pandas, NumPy                                             |
| Visualization   | Matplotlib, Seaborn                                       |
| Statistics      | SciPy (ttest_ind, spearmanr, f_oneway)                   |
| NLP             | NLTK (stopwords, stemmer, lemmatizer, POS tagger), re     |
| ML              | Scikit-learn (Logistic Regression, Random Forest, Naive Bayes, TF-IDF, GridSearchCV) |

---

## Pipeline Overview

### 1. Data Loading & Inspection
- Loaded two CSVs: restaurant reviews and restaurant metadata
- Inspected shape, column names, data types, duplicate counts, and null value percentages

### 2. Data Wrangling
- Renamed `Name` → `Restaurant` in metadata to enable the join
- Stripped whitespace and lowercased restaurant names for consistent matching
- Removed duplicate rows; filled missing values (`"Unknown"` for text, `0` for numeric)
- Merged datasets via a **left join** on `Restaurant` to retain all review records

### 3. Exploratory Data Analysis (15 Charts)

| # | Chart | Type | Key Insight |
|---|-------|------|-------------|
| 1 | Rating Distribution | Histogram | Ratings skew toward higher values |
| 2 | Top 10 Restaurants by Reviews | Bar | A few restaurants dominate review counts |
| 3 | Top 10 by Average Rating | Bar | Top-rated restaurants maintain consistent quality |
| 4 | Top 10 Cuisines | Bar | A small set of cuisines dominate demand |
| 5 | Reviews Over Time | Line | Seasonal peaks in customer activity |
| 6 | Pictures Distribution | Histogram | Most restaurants have few pictures — uneven engagement |
| 7 | Cost vs Rating | Scatter | Higher cost does not guarantee higher ratings |
| 8 | Top Cuisines by Reviews | Bar | Strong review engagement in dominant cuisines |
| 9 | Top Restaurant Timings | Bar | Peak-hour clustering in operating times |
| 10 | Top 10 Active Reviewers | Bar | Small group of users contributes most reviews |
| 11 | Missing Values per Column | Bar | Data quality audit visualization |
| 13 | Rating by Top 10 Cuisines | Boxplot | Rating variance differs across cuisine types |
| 14 | Correlation Heatmap | Heatmap | Relationships between Cost, Rating, Pictures |
| 15 | Pair Plot | Scatter matrix | Multi-variable relationship overview |

### 4. Hypothesis Testing

| # | Hypothesis | Test | Conclusion |
|---|------------|------|------------|
| H1 | Cost influences ratings | Independent T-test | Compared ratings of high-cost vs low-cost groups |
| H2 | Pictures count influences ratings | Spearman Correlation | Non-parametric test for ranked relationship |
| H3 | Cuisine type affects ratings | One-Way ANOVA | Compared ratings across top 3 cuisine groups |

### 5. Feature Engineering & Preprocessing

- **Missing values:** Median imputation for numeric; `"Unknown"` placeholder for categorical
- **Outlier treatment:** IQR (Interquartile Range) method on `Rating`, `Cost`, `Pictures`
- **Encoding:** Label Encoding + One-Hot Encoding for categorical columns
- **Text preprocessing pipeline:**
  - Contraction expansion → Lowercasing → Punctuation removal → URL removal
  - Stopword removal → Whitespace normalization → Tokenization
  - Stemming (Porter) + Lemmatization → POS tagging
- **Vectorization:** TF-IDF (max 5,000 features, English stopwords)
- **Feature selection:** Correlation-based (drop features with correlation > 0.85)
- **Scaling:** StandardScaler (mean=0, std=1)
- **New features created:** `Cost_per_Review`, `Rating_Category`, `High_Rating`
- **Train/test split:** 80% train — 20% test

### 6. Machine Learning Models

Ratings were converted to 3 sentiment classes: **Negative** (≤2), **Neutral** (3), **Positive** (>3).

| Model | Tuning | Key Params Searched |
|-------|--------|---------------------|
| Logistic Regression | GridSearchCV (5-fold) | C, penalty, solver |
| Random Forest | GridSearchCV (3-fold) | n_estimators, max_depth, min_samples |
| Naive Bayes (Multinomial) | GridSearchCV (3-fold) | alpha, fit_prior |

**Evaluation metrics:** Accuracy, Precision, Recall, F1 Score  
**Final model selected:** Random Forest Classifier — best overall performance across metrics.

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/dhwaniparikh42/zomato-rating-analysis
cd "Zomato Project"
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy nltk
```

### 3. Download NLTK resources (first run only)

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

### 4. Run the notebook

Open `Zomato.ipynb` in Jupyter Notebook or Google Colab and run all cells top-to-bottom.

> **Note:** Update file paths in the data-loading cells if running locally (cells currently use `/content/` paths designed for Google Colab).

---

## Key Business Insights

- High restaurant cost does not guarantee high ratings — value-for-money is a stronger driver of satisfaction.
- A small number of cuisines and restaurants capture the majority of customer engagement.
- Peak operating hours are clustered, suggesting staffing and inventory can be optimized around demand patterns.
- Restaurants with more pictures tend to attract greater customer attention.
- Sentiment classification via ML can help platforms proactively flag dissatisfied customers.

---

## Conclusion

The project successfully merged and cleaned two datasets, performed structured EDA with 15 visualizations, validated three business hypotheses using statistical tests, and built three classification models with hyperparameter tuning. The Random Forest model was selected as the final model for its superior evaluation metrics. The resulting pipeline supports data-driven decision-making for improving restaurant services on the Zomato platform.
