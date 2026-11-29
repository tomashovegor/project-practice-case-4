# Kaggle Competition Skill

This skill provides guidance for participating in Kaggle competitions and working with Kaggle datasets for machine learning projects.

## Overview

This skill covers:
- Kaggle competition setup and submission process
- Working with Kaggle datasets
- Kaggle API usage and authentication
- Competition-specific strategies
- Notebook sharing and collaboration
- Best practices for Kaggle competitions

## Kaggle Competitions

### Competition Types

1. **Supervised Learning**: 
   - Regression (predict continuous values)
   - Classification (predict categories)
   - Multi-class classification

2. **Time Series Forecasting**:
   - Predict future values based on historical data
   - Important: proper cross-validation strategy

3. **Computer Vision**:
   - Image classification, object detection
   - Requires deep learning frameworks

4. **Natural Language Processing**:
   - Text classification, NER, sentiment analysis
   - Requires NLP libraries

5. **Tabular Data**:
   - Mixed feature types (categorical and numerical)
   - Often best solved with gradient boosting

## Kaggle API Setup

### Installation and Authentication

```bash
# Install Kaggle API
pip install kaggle

# Create API token
# 1. Go to https://www.kaggle.com/settings/account
# 2. Click "Create New Token"
# 3. This downloads kaggle.json

# Move to correct location
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Common Kaggle CLI Commands

```bash
# List competitions
kaggle competitions list

# Download competition data
kaggle competitions download -c competition-name

# Download specific dataset
kaggle datasets download -d dataset-owner/dataset-name

# Upload submission
kaggle competitions submit -c competition-name -f submission.csv -m "message"

# List competition leaderboard
kaggle competitions leaderboard -c competition-name
```

## Working with Datasets

### Loading Kaggle Datasets in Notebooks

```python
# Using Kaggle API in notebook
import kaggle

# Download dataset
kaggle.api.dataset_download_files('dataset-owner/dataset-name', path='.', unzip=True)

# Or use pandas directly for small datasets
import pandas as pd

# From Kaggle competitions
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
```

### Common Dataset Issues

1. **Train/Test Mismatch**: Columns or distributions differ between train and test
   - Solution: Check test data before modeling, handle missing features

2. **Data Leakage**: Test data features that leak information
   - Solution: Carefully read problem description, understand time splits

3. **Imbalanced Classes**: One class dominates
   - Solution: Use stratified split, appropriate metrics, class weights

## Competition Workflow

### 1. Understanding the Problem
- Read problem description carefully
- Understand evaluation metric
- Check if it's time series (affects CV strategy)
- Note any special rules or constraints

### 2. Data Exploration
```python
# Basic EDA
train_df.shape
train_df.info()
train_df.describe()
train_df.isnull().sum()

# Check target distribution
train_df['target'].value_counts()

# Check test data
test_df.head()
test_df.info()
```

### 3. Baseline Submission
- Create simple model quickly
- Get submission format right
- Use as baseline for future improvements
- Check leaderboard position

### 4. Iterative Improvement
- Feature engineering
- Try different models
- Hyperparameter tuning
- Ensemble different approaches
- Monitor overfitting

### 5. Final Submission
- Use best-performing approach
- Consider ensemble of models
- Validate on holdout set
- Submit before deadline

## Submission Format

### Understanding the Format
- Always check `sample_submission.csv`
- Match exact format, column names, and data types
- Usually one row per test sample
- File named exactly as specified

### Creating Submission

```python
# Binary classification example
y_pred = model.predict_proba(X_test)[:, 1]

submission = pd.DataFrame({
    'id': test_df['id'],
    'target': y_pred
})

submission.to_csv('submission.csv', index=False)

# Verify format
print(submission.head())
print(submission.shape)
```

## Common Kaggle Strategies

### Feature Engineering
1. Create domain-specific features
2. Interaction features (combinations of existing features)
3. Polynomial features
4. Statistical aggregations
5. Target encoding for categorical features

### Modeling Strategies
1. **Gradient Boosting**: CatBoost, XGBoost, LightGBM (often best for tabular)
2. **Ensemble Methods**: Random Forest, Voting, Stacking
3. **Deep Learning**: Neural networks for complex data
4. **Blending/Stacking**: Combine predictions from multiple models

### Cross-Validation
- For time series: Use forward chaining, not random split
- For regular data: Use StratifiedKFold
- Monitor CV score vs leaderboard score for overfitting

### Avoiding Overfitting
- Monitor validation performance
- Use regularization
- Ensemble different model types
- Avoid tuning too heavily on leaderboard

## Kaggle Notebooks

### Notebook Best Practices
1. Clear structure with markdown headers
2. Document your approach
3. Share with community for feedback
4. Version control your notebooks
5. Make notebooks reproducible

### Notebook Collaboration
- Fork and modify existing notebooks
- Leave comments and feedback
- Share insights with community
- Link to discussions

## Leaderboard Dynamics

### Understanding Leaderboard
- Public leaderboard: Score on subset of test data
- Private leaderboard: Final score (revealed after competition)
- Overfitting to public leaderboard is common

### Leaderboard Shakeup
- When public != private: Suggests leaderboard overfitting
- Best practices reduce this:
  - Don't tune specifically for public score
  - Use cross-validation more than leaderboard
  - Ensemble different approaches

## Common Competition Mistakes

1. **Not Reading Problem Carefully**
   - Solution: Reread multiple times, check discussion forums

2. **Submitting Wrong Format**
   - Solution: Always check sample_submission.csv first

3. **Leakage/Cheating**
   - Solution: Understand problem context, check discussions

4. **Overfitting to Public Leaderboard**
   - Solution: Trust CV scores, don't retrain many times

5. **Not Starting Early**
   - Solution: Get baseline in first week, iterate over time

## Resources

### Learning Resources
- [Kaggle Learn Micro-courses](https://www.kaggle.com/learn)
- [Kaggle Discussions](https://www.kaggle.com/discussion)
- [Kaggle Code (Notebooks)](https://www.kaggle.com/code)
- [Kaggle Blog](https://www.kaggle.com/blog)

### Tools
- [Kaggle API](https://github.com/Kaggle/kaggle-api)
- [kagglehub](https://github.com/Kaggle/kagglehub): New Python package for downloading datasets

### Popular Competitions
- Tabular competitions
- Computer vision challenges
- NLP competitions
- Time series forecasting

## Integration with OpenCode

When working on Kaggle competitions in OpenCode:

1. **Configure Git**:
   - Add `.kaggle` to `.gitignore` (contains API keys)
   - Add `data/` to `.gitignore` (large datasets)

2. **Project Structure**:
   ```
   project/
   ├── data/              # Kaggle datasets (gitignore)
   ├── notebooks/         # Analysis notebooks
   ├── src/              # Reusable code
   ├── submissions/      # Submission CSVs
   └── requirements.txt  # Dependencies
   ```

3. **Reproducibility**:
   - Document Kaggle competition ID
   - Save submission dates and scores
   - Version your approach

## Related Skills

- Python Data Science: Core ML and data analysis
- OpenCode: Project management and version control
