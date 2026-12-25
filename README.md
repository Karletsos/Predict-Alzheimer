# Alzheimer's Disease Classification

A Python machine learning project exploring binary classification on a healthcare dataset. It compares **Decision Trees** and **K-Nearest Neighbors (KNN)**, including baseline models, hyperparameter tuning, feature analysis and sensitivity to different train/test splits.

The goal is to understand how preprocessing, model selection and evaluation affect classification performance, rather than to build a clinical diagnostic tool.

## Highlights

- Exploratory data analysis with pandas, NumPy, Matplotlib and seaborn.
- Feature selection using Decision Tree feature importance and feature scaling for KNN.
- Model tuning with 5-fold cross-validation, optimising the F1-score.
- Comparison of accuracy, precision, recall and F1-score, with confusion matrices.
- Evaluation across five different train/test ratios.

## Dataset

The project uses the [Alzheimer's Disease Dataset on Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset), downloaded through `kagglehub`.

The target variable is `Diagnosis` (0 or 1). The available features include demographic, lifestyle, clinical, cognitive and functional variables. The script removes identifier columns from the Decision Tree input and explores missing values, distributions and correlations before training.

## Methodology

```mermaid
flowchart TD
    A[Kaggle dataset] --> B[Exploration and preprocessing]
    B --> C[Decision Tree]
    B --> D[K-Nearest Neighbors]
    C --> E[Feature importance and grid search]
    D --> F[Feature scaling and randomised search]
    E --> G[Model evaluation]
    F --> G
    G --> H[Compare five train/test splits]
```

| Model | Approach | Hyperparameters explored |
|---|---|---|
| Decision Tree | Baseline classifier, feature-importance analysis, feature reduction, then grid search | Maximum depth, minimum samples per split and leaf, splitting criterion |
| KNN | Selected features, standardisation, neighbour-count analysis, then randomised search | Number of neighbours, weighting, distance metric and search algorithm |

Both hyperparameter searches use five folds and F1 as the scoring metric. For KNN, the scaler is fitted on training data before transforming the test data.

## Evaluation and outputs

The script generates classification reports and confusion matrices for the baseline and tuned models. It also visualises feature importance, tree structure and KNN accuracy as the number of neighbours changes.

The final comparison uses train/test splits of **60/40, 70/30, 67/33, 80/20 and 82/18**, storing the four metrics for each model in a pandas DataFrame called `results_df`.

Decision Trees provide an interpretable view of feature importance and decision paths; KNN offers a complementary distance-based approach whose performance depends on scaling and neighbour selection.

Numerical results are generated when the experiment runs. A fixed results table is not included in this repository.

## Getting started

The project is a Python export of a Google Colab notebook. To explore the experiment locally:

```bash
git clone https://github.com/Karletsos/Predict-Alzheimer.git
cd Predict-Alzheimer
python -m pip install pandas numpy scikit-learn matplotlib seaborn kagglehub
python -i "predict_alzheimer's_disease.py"
```

The dataset is downloaded on first execution, so internet access is required. Plot windows may need to be closed to proceed through the script. After execution, the final comparison can be displayed in the Python session:

```python
print(results_df.to_string(index=False))
```

## Limitations and future work

This is an exploratory academic project, not a clinically validated model. The current workflow uses a single public dataset and compares models with different feature inputs in parts of the experiment. Future work would include a shared preprocessing pipeline, feature selection within cross-validation, an untouched final test set, repeated stratified evaluation and version-pinned dependencies.

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · KaggleHub
