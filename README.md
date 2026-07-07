# Dry Bean Classification: Comparative Machine Learning Analysis

## Overview

This project presents a comparative machine learning analysis for classifying dry bean varieties using morphological characteristics.

The goal is to classify dry beans into different categories based on geometric features extracted from bean images. The project compares traditional machine learning models using Scikit-Learn with a scalable Apache Spark ML implementation.

The main models used in this project are:

* K-Nearest Neighbors
* Random Forest
* Apache Spark ML Random Forest

## Project Objectives

The main objectives of this project are to:

* Classify dry bean varieties using morphological features
* Compare KNN and Random Forest model performance
* Apply data preprocessing and cleaning techniques
* Remove duplicate and invalid records
* Perform correlation-based feature selection
* Remove outliers using the IQR method
* Evaluate model performance using accuracy, F1-score, and AUC
* Demonstrate scalable machine learning using Apache Spark MLlib

## Dataset

The project uses the Dry Bean Dataset from the UCI Machine Learning Repository.

The dataset contains geometric and morphological features of dry beans and includes 7 bean classes.

The original dataset includes:

* 13,611 total rows
* 16 numerical geometric features
* 7 bean classes

The target column is:

```text
Class
```

## Bean Classes

The dataset includes the following dry bean varieties:

* SEKER
* BARBUNYA
* BOMBAY
* CALI
* DERMASON
* HOROZ
* SIRA

## Features

The original dataset includes morphological features such as:

* Area
* Perimeter
* MajorAxisLength
* MinorAxisLength
* AspectRatio
* Eccentricity
* ConvexArea
* EquivDiameter
* Extent
* Solidity
* Roundness
* Compactness
* ShapeFactor1
* ShapeFactor2
* ShapeFactor3
* ShapeFactor4

## Data Preprocessing

The preprocessing workflow included several steps to improve data quality and model performance.

### Missing Values Check

The dataset was checked for missing values. No missing values were found.

### Duplicate Removal

Duplicate rows were identified and removed in the Spark workflow to reduce bias and improve data integrity.

### Label Encoding

The categorical bean classes were converted into numerical labels so they could be used by machine learning algorithms.

Example:

```text
SEKER → 0
BARBUNYA → 1
BOMBAY → 2
CALI → 3
```

### Feature Scaling

StandardScaler was applied to normalize numerical features. This step is especially important for distance-based algorithms such as KNN.

## Feature Selection

Correlation analysis was used to reduce multicollinearity between features.

Highly correlated features with correlation greater than 0.9 were removed.

The feature set was reduced from 16 features to 7 selected features:

* Area
* AspectRatio
* Extent
* Solidity
* Roundness
* ShapeFactor2
* ShapeFactor4

This helped reduce redundancy and improve computational efficiency.

## Outlier Removal

Outliers were removed using the Interquartile Range method.

The IQR formula used was:

```text
IQR = Q3 - Q1
Lower Bound = Q1 - 1.5 × IQR
Upper Bound = Q3 + 1.5 × IQR
```

Rows outside the valid range were removed.

A total of 2,198 rows were removed during outlier filtering.

## Train-Test Split

The cleaned dataset was split into training and testing sets using a 70/30 split.

The final split included approximately:

* 7,989 training samples
* 3,424 testing samples

## Models Used

## 1. K-Nearest Neighbors

KNN is a non-parametric and instance-based classification algorithm. It classifies new data points based on the majority class of the nearest neighbors.

The project tested different K values and found that the best performance was achieved around K = 7.

Key result:

```text
KNN Testing Accuracy: 91.06%
Macro-Average AUC: 0.97
```

## 2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction accuracy and reduce overfitting.

The model was trained using multiple numbers of trees to evaluate performance stability.

Key result:

```text
Random Forest Testing Accuracy: 91.91%
Macro-Average AUC: 0.99
Macro F1-Score: 0.92
```

Random Forest achieved the strongest overall performance in the traditional machine learning environment.

## 3. Apache Spark ML

Apache Spark ML was used to demonstrate scalable machine learning capabilities.

The Spark workflow included:

* Loading the dataset
* Removing duplicates
* Feature vector assembly
* Correlation-based feature selection
* IQR-based outlier removal
* Label indexing
* Random Forest classification
* Accuracy and F1 evaluation
* Confusion matrix generation
* Macro-average ROC/AUC calculation

Spark ML provides an efficient way to process and model larger datasets in distributed environments.

## Model Performance Summary

| Model                         | Testing Accuracy |                  AUC |
| ----------------------------- | ---------------: | -------------------: |
| KNN                           |           91.06% |                 0.97 |
| Random Forest                 |           91.91% |                 0.99 |
| Spark LSH / Spark ML Approach |           91.50% | Noted as competitive |

## Key Findings

* Random Forest achieved the highest overall testing accuracy.
* KNN performed strongly after feature scaling and preprocessing.
* Feature selection reduced redundancy and improved efficiency.
* Outlier removal improved model stability.
* Spark ML demonstrated strong scalability potential.
* Some bean classes were more difficult to classify due to overlapping morphological characteristics.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Apache Spark
* PySpark MLlib
* Jupyter Notebook

## Project Files

```text
dry-bean-classification-ml-analysis/
├── DataEngineering_KNN.ipynb
├── DataEngineering_Spark.ipynb
├── Dry Bean Classification_ A Comparative Machine Learning Analysis.pptx
├── README.md
└── dataset/
    └── Dry_Bean_Dataset.csv
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/dry-bean-classification-ml-analysis.git
```

2. Open the project folder:

```bash
cd dry-bean-classification-ml-analysis
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn pyspark
```

4. Open the notebooks:

```bash
jupyter notebook
```

5. Run:

```text
DataEngineering_KNN.ipynb
DataEngineering_Spark.ipynb
```

## Conclusion

This project demonstrates how machine learning can be used to classify dry bean varieties based on morphological features.

Random Forest achieved the best overall performance, while KNN also produced strong results after scaling and preprocessing. The Spark implementation showed how the same classification workflow can be adapted for scalable data engineering and distributed machine learning environments.

The project highlights the importance of data preprocessing, feature selection, outlier removal, model comparison, and evaluation metrics in building reliable machine learning systems.

## Future Improvements

Future work may include:

* GridSearchCV for hyperparameter tuning
* K-Fold cross-validation
* Feature importance visualization
* Testing additional models such as SVM and Gradient Boosting
* Deploying the trained model as a web application
* Building an automated pipeline for preprocessing and prediction

## References

* UCI Machine Learning Repository: Dry Bean Dataset
* Scikit-Learn Documentation
* Apache Spark MLlib Documentation
* Random Forest Classification
* K-Nearest Neighbors Classification
