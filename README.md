# ML-Benchmark-Lab | Ionosphere Classification

### Beyond Accuracy — Reproducible Machine Learning, Statistical Inference and Model Optimisation

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

## Overview

Is a more complex machine learning model genuinely better, or does it simply benefit from favourable data partitions and hyperparameter configurations?

ML-Benchmark-Lab investigates this question through a systematic comparison of Logistic Regression and Radial Basis Function Support Vector Machines (RBF SVM) using the UCI Ionosphere dataset.

The project extends beyond conventional model training by incorporating quantitative dataset analysis, leakage-aware preprocessing, nested cross-validation, corrected statistical inference, systematic failure analysis and independent experimental reproduction.

The objective is not simply to achieve high classification accuracy, but to establish whether that performance is reliable, statistically supported and reproducible.

## Key Achievements

| Achievement | Result |
|---|---:|
| Tuned RBF SVM balanced accuracy | **94.23%** |
| Fixed RBF SVM ROC-AUC | **0.9808** |
| Minority-class error reduction | **50.61%** |
| SVM advantage after tuning | **9.35 percentage points** |
| Corrected statistical significance | **p = 0.0000312** |
| Outer cross-validation folds | **25** |
| Verification model fits | **1,000** |
| Inner-fold standardisation checks | **900** |
| Numerical discrepancies at reported precision | **0** |

## Experimental Architecture

```mermaid
flowchart TD
    A[Raw ARFF Dataset] --> B[Data Ingestion and Validation]
    B --> C[Data Cleaning]
    C --> D[Exploratory Data Analysis]
    D --> E[Repeated Stratified Cross-Validation]
    E --> F[Fixed Model Benchmarking]
    E --> G[Nested Hyperparameter Optimisation]
    F --> H[Held-Out Performance Evaluation]
    G --> H
    H --> I[Corrected Statistical Inference]
    H --> J[Misclassification Analysis]
    I --> K[Reproducibility Verification]
    J --> K
```

## 1. Understanding the Dataset

The Ionosphere dataset contains radar measurements represented through real and imaginary signal components. The classification objective is to distinguish good radar returns from bad radar returns.

**Source:** [UCI Machine Learning Repository — Ionosphere](https://doi.org/10.24432/C5W01B)

### Dataset characteristics

| Property | Value |
|---|---:|
| Original observations | 351 |
| Original predictors | 34 |
| Cleaned observations | 350 |
| Retained predictors | 33 |
| Good returns | 225 |
| Bad returns | 125 |
| Missing values | 0 |
| Duplicate observations removed | 1 |
| Constant predictors removed | 1 |

The moderate class imbalance motivates the use of balanced accuracy rather than relying exclusively on conventional accuracy.

### Exploratory Data Analysis

The dataset was investigated quantitatively before selecting machine learning methods.

- Class distribution and imbalance analysis
- Duplicate and constant-feature detection
- Feature distributions and descriptive statistics
- Pearson correlation analysis
- Principal Component Analysis (PCA)
- Fisher discriminative ratios
- Feature redundancy and dataset complexity

### Key analytical findings

| Analysis | Finding |
|---|---:|
| Mean absolute feature correlation | 0.2305 |
| Maximum absolute feature correlation | ~0.825 |
| Variance explained by first two principal components | 39.54% |
| Components required to retain 95% variance | 24 |
| Maximum Fisher discriminative ratio | 0.6052 |
| Normalised Fisher complexity | 0.6230 |

PCA revealed that variance is distributed across numerous dimensions, limiting opportunities for aggressive dimensionality reduction.

The observed class overlap motivated investigating nonlinear classifiers without assuming that the original feature space was necessarily linearly inseparable.

## 2. Model Selection

Three classifiers establish a structured benchmarking hierarchy.

| Model | Purpose |
|---|---|
| Majority-class classifier | Establish a naive performance baseline |
| Logistic Regression | Evaluate linear classification with L2 regularisation |
| RBF Support Vector Machine | Investigate nonlinear decision boundaries |

Logistic Regression provides an interpretable linear comparator, while RBF SVM enables more flexible decision boundaries through kernel-based similarity.

The experiment investigates whether this additional flexibility delivers measurable predictive improvements.

## 3. Experimental Design

### Repeated stratified cross-validation

A single train-test split can produce misleading results, particularly for relatively small datasets.

The project therefore uses repeated stratified five-fold cross-validation.

| Configuration | Value |
|---|---|
| Outer folds | 5 |
| Repetitions | 5 |
| Total evaluation folds per model | 25 |
| Random seed | 42 |
| Training observations per fold | 280 |
| Validation observations per fold | 70 |
| Primary metric | Balanced accuracy |
| Preprocessing | Fold-specific StandardScaler |

All competing classifiers use identical validation partitions to ensure fair, paired comparisons.

### Data leakage prevention

Standardisation is performed within model pipelines rather than before cross-validation.

This ensures that validation observations do not influence the preprocessing statistics used during model training.

## 4. Classification Benchmark

Results are reported as mean performance across 25 held-out validation folds.

| Metric | Majority Baseline | Logistic Regression | RBF SVM |
|---|---:|---:|---:|
| Accuracy | 0.6429 | 0.8829 | **0.9417** |
| Balanced Accuracy | 0.5000 | 0.8506 | **0.9259** |
| Macro Precision | 0.3214 | 0.8951 | **0.9484** |
| Macro F1 | 0.3913 | 0.8648 | **0.9347** |
| ROC-AUC | 0.5000 | 0.9060 | **0.9808** |
| Matthews Correlation Coefficient | 0.0000 | 0.7438 | **0.8738** |

### Performance consistency

| Model | Mean Balanced Accuracy | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.8506 | 0.0483 |
| RBF SVM | **0.9259** | **0.0358** |

RBF SVM achieved higher balanced accuracy across all 25 outer validation folds while exhibiting lower observed performance variability.

## 5. Beyond Accuracy: Model Failure Analysis

Aggregate performance metrics do not reveal which observations a model struggles to classify.

This project investigates class-specific errors and persistent misclassifications across repeated cross-validation.

| Error category | Logistic Regression | RBF SVM |
|---|---:|---:|
| Bad returns incorrectly classified | 164 | **81** |
| Good returns incorrectly classified | 41 | **21** |
| Persistently misclassified bad observations | 23 | **14** |
| Bad-class recall | 73.76% | **87.04%** |

The aggregated confusion matrices contain 1,750 held-out predictions from 350 distinct observations. Persistent misclassifications refer to distinct observations incorrectly predicted across all five repetitions.

### Key finding

RBF SVM reduces minority-class classification errors by **50.61%**, demonstrating that its improvement extends beyond overall accuracy.

The persistent error analysis also identifies observations that remain difficult to classify regardless of changes to the training partition.

## 6. Nested Hyperparameter Optimisation

Does the original model ranking remain valid after both classifiers undergo hyperparameter selection?

To investigate this, a nested cross-validation sensitivity experiment was conducted.

### Hyperparameter search space

| Model | Parameter | Candidate values |
|---|---|---|
| Logistic Regression | C | 0.1, 1, 10 |
| RBF SVM | C | 0.1, 1, 10 |
| RBF SVM | Gamma | scale, 0.01, 0.1 |

### Nested validation architecture

```mermaid
flowchart TD
    A[Outer Cross-Validation] --> B[Outer Training Set: 280 Samples]
    A --> C[Outer Validation Set: 70 Samples]
    B --> D[Inner Stratified 3-Fold CV]
    D --> E[Fit StandardScaler on Inner Training Data]
    E --> F[Evaluate Candidate Hyperparameters]
    F --> G[Select Highest Balanced Accuracy]
    G --> H[Refit Pipeline on Outer Training Set]
    H --> I[Final Held-Out Evaluation]
    C --> I
```

The outer validation partition remains excluded from preprocessing, model fitting and hyperparameter selection until final evaluation.

### Optimisation results

| Model | Fixed | Tuned | Change |
|---|---:|---:|---:|
| Logistic Regression | 85.06% | 84.88% | −0.18 pp |
| RBF SVM | 92.59% | **94.23%** | +1.64 pp |

The observed performance gap increases from 7.53 to 9.35 percentage points after tuning.

Hyperparameter selection preserves the original model ranking, supporting its robustness within the evaluated configurations.

## 7. Statistical Inference

Higher average accuracy does not automatically establish statistically significant superiority.

Ordinary statistical tests can underestimate uncertainty when cross-validation training partitions overlap. To address this, the project implements the **Nadeau–Bengio corrected repeated cross-validation t-test**.

The corrected standard error is calculated as:

$$
SE_{corrected} =
\sqrt{
\left(\frac{1}{n}+\frac{n_{validation}}{n_{training}}\right)s_d^2
}
$$

Where:

- n represents the number of paired fold comparisons.
- s_d represents the sample standard deviation of paired differences.
- The validation-to-training ratio accounts approximately for cross-validation dependence.

### Statistical results

| Comparison | Mean Difference | Corrected 95% CI | Corrected p-value |
|---|---:|---:|---:|
| Fixed SVM vs LR | 7.53 pp | [3.28, 11.78] pp | 0.00125 |
| Tuned SVM vs LR | 9.35 pp | [5.58, 13.13] pp | 0.0000312 |

Both confidence intervals exclude zero, providing statistical evidence of superior balanced accuracy for RBF SVM under the evaluated configurations.

These tests establish differences between classifiers, not the statistical significance of tuning itself.

## 8. Independent Reproducibility Verification

A separate verification experiment was executed to independently reproduce the reported Ionosphere results and investigate potential methodological inconsistencies.

### Verification results

- [x] Original dataset characteristics reproduced
- [x] Cleaned dataset and row ordering verified
- [x] Fixed Logistic Regression results reproduced
- [x] Fixed RBF SVM results reproduced
- [x] Tuned Logistic Regression results reproduced
- [x] Tuned RBF SVM results reproduced
- [x] Corrected p-values reproduced
- [x] Corrected confidence intervals reproduced
- [x] All 25 outer partitions verified
- [x] All 900 inner-fold standardisation checks passed
- [x] Outer validation exclusion verified
- [x] Software versions recorded

### Reported versus reproduced results

| Experiment | Reported | Reproduced |
|---|---:|---:|
| Fixed Logistic Regression | 0.8506 | 0.8506 |
| Fixed RBF SVM | 0.9259 | 0.9259 |
| Tuned Logistic Regression | 0.8488 | 0.8488 |
| Tuned RBF SVM | 0.9423 | 0.9423 |
| Fixed corrected p-value | 0.00125 | 0.00124690 |
| Tuned corrected p-value | 0.0000312 | 0.0000311674 |

All supplied numerical references were reproduced at their reported precision.

### Verification artifacts

| File | Purpose |
|---|---|
| `summary.csv` | Aggregated performance results |
| `fold_scores.csv` | Individual evaluation fold scores |
| `selected_hyperparameters.csv` | Selected model configurations |
| `corrected_tests.csv` | Statistical inference results |
| `reported_vs_reproduced.csv` | Reproducibility comparison |
| `software_versions.csv` | Experimental environment |

The verification also confirms that inner-fold scaling statistics were derived exclusively from training observations.

## 9. Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | scikit-learn |
| Numerical Computing | NumPy |
| Data Processing | pandas |
| Statistical Computing | SciPy |
| Data Visualisation | Matplotlib, Seaborn |
| Experimentation | Jupyter Notebook |
| Version Control | Git, GitHub |

## 10. Getting Started

Clone the repository:

```bash
git clone https://github.com/Ihfaz-Hussain/ML-Benchmark-Lab.git
cd ML-Benchmark-Lab
```

Create an isolated Python environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the Jupyter notebooks in their intended experimental order.

### Core experimental notebooks

| Notebook | Purpose |
|---|---|
| `03_ionosphere_baseline.ipynb` | Fixed-configuration model benchmarking |
| `04_hyperparameter_tuning.ipynb` | Nested hyperparameter selection and reproducibility verification |

Consult the recorded software versions when reproducing the experiments.

## 11. Engineering Principles

This project is built around six fundamental machine learning principles.

**Reproducibility:** Deterministic experimental partitions, documented configurations and preserved evaluation artifacts.

**Experimental fairness:** Identical validation partitions for competing classifiers.

**Data integrity:** Duplicate detection, constant-feature removal and leakage-aware preprocessing.

**Statistical validity:** Corrected hypothesis testing and confidence intervals.

**Transparency:** Class-specific errors, persistent misclassifications and fold-level results.

**Critical evaluation:** Distinguishing observed improvements from statistically supported conclusions.

## 12. Limitations

- The dataset contains a relatively small number of observations.
- No independent external radar dataset was evaluated.
- Hyperparameter search spaces are intentionally limited.
- Corrected statistical inference remains approximate.
- PCA was exploratory rather than part of the predictive pipeline.
- Superior performance on Ionosphere does not establish universal superiority of RBF SVM.

## 13. Development Roadmap

Future extensions aim to transform the notebook-based benchmark into a reusable machine learning experimentation framework.

- [x] Data ingestion and validation
- [x] Quantitative exploratory data analysis
- [x] Baseline classifier implementation
- [x] Repeated stratified cross-validation
- [x] Nested hyperparameter optimisation
- [x] Corrected statistical inference
- [x] Systematic misclassification analysis
- [x] Independent reproducibility verification
- [ ] Modular experiment execution pipeline
- [ ] Configuration-driven model benchmarking
- [ ] Automated unit and integration testing
- [ ] Bayesian hyperparameter optimisation
- [ ] Model explainability and feature attribution
- [ ] MLflow experiment tracking
- [ ] Automated benchmark report generation
- [ ] Docker-based environment reproducibility
- [ ] GitHub Actions CI/CD

## References

1. Sigillito et al. (1989). [Ionosphere Dataset — UCI Machine Learning Repository](https://doi.org/10.24432/C5W01B).
2. Cortes & Vapnik (1995). [Support-vector networks](https://doi.org/10.1007/BF00994018).
3. Nadeau & Bengio (2003). [Inference for the generalization error](https://doi.org/10.1023/A:1024068626366).
4. Ho & Basu (2002). Complexity measures of supervised classification problems.
5. [Scikit-learn Documentation](https://scikit-learn.org/stable/).

## Author and Project Context

**Ihfaz Hussain**

BSc Computer Science with Artificial Intelligence  
University of Nottingham Malaysia

Developed within a collaborative academic machine learning investigation, with this repository documentation focusing on Ionosphere classification and reproducibility verification.

Research interests include machine learning engineering, statistical learning, optimisation and applied artificial intelligence.

[GitHub Profile](https://github.com/Ihfaz-Hussain)

---

**Accurate models are useful. Reproducible, statistically defensible models are trustworthy.**