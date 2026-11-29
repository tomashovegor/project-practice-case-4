# Python Data Science Skill

This skill provides guidance for working with Python data science and machine learning libraries commonly used in data analysis and predictive modeling projects.

## Overview

This skill covers best practices and usage patterns for:
- Data manipulation and analysis (pandas, numpy)
- Statistical analysis (scipy.stats)
- Machine learning (scikit-learn)
- Visualization (matplotlib, seaborn)
- Gradient boosting (CatBoost, XGBoost)
- Jupyter notebooks and interactive development

## Key Libraries

### Data Manipulation
- **pandas**: Data frames, series, groupby operations, time series
- **numpy**: Arrays, numerical operations, linear algebra
- **polars**: Fast alternative to pandas for large datasets

### Statistical Analysis
- **scipy.stats**: Hypothesis testing, distributions, statistical functions
- **pingouin**: User-friendly statistical tests

### Machine Learning
- **scikit-learn**: 
  - Classification: LogisticRegression, RandomForestClassifier, GradientBoostingClassifier
  - Preprocessing: StandardScaler, OneHotEncoder, ColumnTransformer
  - Model selection: train_test_split, cross_val_score, GridSearchCV
  - Metrics: accuracy_score, ROC-AUC, F1-score, confusion_matrix
  
- **CatBoost**: Gradient boosting with categorical feature support
- **XGBoost**: High-performance gradient boosting
- **LightGBM**: Fast gradient boosting framework

### Visualization
- **matplotlib**: Low-level plotting library
- **seaborn**: Statistical data visualization built on matplotlib
- **plotly**: Interactive visualizations

### Jupyter/IPython
- Magic commands: %matplotlib inline, %time, %%timeit
- Display utilities: display(), Markdown(), HTML()
- Interactive widgets: ipywidgets

## Best Practices

### Data Pipeline
1. Load data with appropriate dtypes
2. Handle missing values explicitly
3. Check for duplicates
4. Validate data quality before modeling
5. Create train/validation/test splits
6. Use pipelines to avoid data leakage

### Feature Engineering
1. Keep track of feature creation logic
2. Document transformations applied
3. Use meaningful feature names
4. Avoid leakage (future information)
5. Scale/normalize appropriately for the algorithm

### Model Development
1. Start with simple baseline models
2. Use cross-validation for robust estimates
3. Monitor train/validation metrics for overfitting
4. Tune hyperparameters systematically
5. Validate on held-out test set

### Reproducibility
1. Set random seeds (RANDOM_STATE = 42)
2. Document environment (requirements.txt)
3. Use version control for code
4. Document model training process
5. Save trained models for reproducibility

## Common Patterns

### Train-Test Split with Stratification
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.25, 
    stratify=y,
    random_state=42
)
```

### Pipeline for Preprocessing + Modeling
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

pipeline.fit(X_train, y_train)
score = pipeline.score(X_test, y_test)
```

### Cross-Validation
```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
print(f"Mean: {scores.mean():.4f}, Std: {scores.std():.4f}")
```

### Model Evaluation
```python
from sklearn.metrics import (
    accuracy_score, 
    roc_auc_score, 
    confusion_matrix,
    classification_report
)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
```

## Common Issues and Solutions

### Data Leakage
**Problem**: Using information that wouldn't be available at prediction time
**Solution**: 
- Apply preprocessing (scaling, encoding) only to training data
- Use pipelines to ensure proper ordering
- Never fit on full data before split

### Overfitting
**Problem**: Model performs well on training but poorly on test data
**Solution**:
- Monitor both train and validation metrics
- Use regularization (L1/L2 penalties)
- Increase training data size
- Reduce model complexity

### Class Imbalance
**Problem**: One class has much more data than the other
**Solution**:
- Use stratified train_test_split
- Use appropriate metrics (ROC-AUC, F1) instead of accuracy
- Consider class weights in model
- Use resampling techniques if needed

### High Memory Usage
**Problem**: Large datasets don't fit in memory
**Solution**:
- Use chunking/batch processing
- Use sparse matrices where appropriate
- Try polars instead of pandas
- Consider feature selection to reduce dimensions

## References

- [scikit-learn documentation](https://scikit-learn.org/)
- [pandas documentation](https://pandas.pydata.org/)
- [CatBoost documentation](https://catboost.ai/)
- [Kaggle Learn Micro-courses](https://www.kaggle.com/learn)

## Related Skills

- Kaggle: For working with Kaggle datasets and competitions
- OpenCode: For project management and collaboration
