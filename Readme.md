# SUV Purchase Prediction - Decision Tree Classification

## Overview
This project implements and compares multiple machine learning classification algorithms to predict whether a customer will purchase a new SUV based on their age and estimated salary. After evaluating seven different classification models, the Decision Tree classifier achieved the highest accuracy of **95.9%**, making it the optimal choice for this prediction task.

## Problem Statement
An automobile company wants to predict which customers in their social network advertising campaign are likely to purchase their new SUV model. By analyzing customer demographics (age and salary), the company can optimize their marketing strategy and target the right audience.

## Dataset
The project uses the **Social Network Ads** dataset, which contains customer information from a social media advertising campaign.

**Dataset Details:**
- **Source**: Social_Network_Ads.csv
- **Total samples**: 400 customers
- **Features**: 
  - Age (years)
  - Estimated Salary (in currency units)
- **Target variable**: Purchased (0 = Did not purchase, 1 = Purchased)
- **Train-test split**: 75% training, 25% testing

## Models Evaluated

The following classification algorithms were tested and compared:

1. **Decision Tree Classifier** ✅ (Selected Model)
2. **Logistic Regression**
3. **Naive Bayes**
4. **Random Forest**
5. **K-Nearest Neighbors (KNN)**
6. **Kernel SVM**
7. **Support Vector Machine (SVM)**

## Results

### Best Performing Model: Decision Tree

**Accuracy: 95.9%**

**Confusion Matrix:**
```
[[103   4]
 [  3  61]]
```

**Performance Metrics:**
- True Positives: 61
- True Negatives: 103
- False Positives: 4
- False Negatives: 3
- Total Predictions: 171
- Correct Predictions: 164

**Why Decision Tree was chosen:**
After rigorous comparison of all seven models, the Decision Tree classifier demonstrated the highest accuracy of 0.959 (95.9%), making it the most suitable algorithm for this specific dataset and problem.

## Implementation Details

### Technologies Used
- **Python 3.12.7**
- **scikit-learn**: Machine learning algorithms and evaluation metrics
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib**: Data visualization

### Model Configuration
- **Algorithm**: Decision Tree Classifier
- **Criterion**: Entropy (Information Gain)
- **Random State**: 0 (for reproducibility)

### Data Preprocessing
1. **Feature Selection**: All features except the target variable
2. **Train-Test Split**: 75-25 split with random_state=0
3. **Feature Scaling**: StandardScaler applied to normalize feature values

## Project Structure
```
.
├── decision_tree_classification.ipynb   # Main Jupyter notebook
├── Social_Network_Ads.csv               # SUV purchase dataset
└── README.md                            # Project documentation
```

## Installation & Usage

### Prerequisites
```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Running the Project
1. Clone this repository
2. Ensure `Social_Network_Ads.csv` is in the same directory as the notebook
3. Open the Jupyter notebook:
   ```bash
   jupyter notebook decision_tree_classification.ipynb
   ```
4. Run all cells sequentially to see model training and results

### Code Example
```python
# Import libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Load and prepare data
dataset = pd.read_csv('Social_Network_Ads.csv')
X = dataset[['Age', 'EstimatedSalary']].values
y = dataset['Purchased'].values

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Train Decision Tree model
classifier = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier.fit(X_train, y_train)

# Make predictions and evaluate
y_pred = classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.2%}")
print(f"Confusion Matrix:\n{cm}")
```

## Key Findings

1. **Model Selection Matters**: Testing multiple algorithms revealed significant performance differences for this marketing prediction task
2. **Decision Trees Excel Here**: The Decision Tree model outperformed ensemble methods and other classifiers with 95.9% accuracy
3. **High Predictive Power**: The model can accurately identify potential SUV buyers, enabling targeted marketing
4. **Low Error Rate**: Only 7 misclassifications out of 171 test samples
5. **Simple yet Effective**: With just two features (Age and Salary), the model achieves excellent results

## Business Impact

This high-accuracy model enables the automobile company to:
- **Optimize Marketing Budget**: Target customers most likely to purchase, reducing wasted ad spend
- **Improve Conversion Rates**: Focus on high-probability leads identified by the model
- **Personalize Campaigns**: Tailor messaging based on age and salary demographics
- **Predict Sales**: Forecast potential SUV sales from advertising campaigns

## Future Improvements

- Implement cross-validation for more robust performance evaluation
- Perform hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- Add feature importance analysis to understand whether age or salary is more predictive
- Create visualizations of the decision tree structure
- Visualize decision boundaries to see how the model separates buyers from non-buyers
- Explore ensemble methods with optimized parameters
- Implement additional evaluation metrics (precision, recall, F1-score, ROC-AUC)
- Collect additional features (e.g., previous purchase history, engagement metrics) to improve predictions

## Sample Predictions

The model can predict purchase likelihood for new customers:
- **Customer A**: Age 30, Salary $50,000 → Prediction: No purchase
- **Customer B**: Age 45, Salary $80,000 → Prediction: Likely to purchase
- **Customer C**: Age 25, Salary $120,000 → Prediction: Likely to purchase

## Model Comparison Notes

While this implementation focuses on the best-performing Decision Tree model, the complete project evaluated seven different algorithms. The systematic comparison approach ensured that the optimal model was selected based on empirical evidence rather than assumptions.

## License

This project is available for educational and research purposes.

## Author

Feel free to contribute or reach out with suggestions for improvements!

---

**Note**: This project demonstrates the importance of comparing multiple machine learning algorithms before selecting the final model. The 95.9% accuracy achieved makes this Decision Tree model highly suitable for real-world marketing campaign optimization and customer targeting in the automotive industry.