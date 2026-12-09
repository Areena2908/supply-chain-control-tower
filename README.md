# Supply Chain Operations Control Tower

[![Live Streamlit App](https://img.shields.io/badge/Live_Demo-Streamlit_Control_Tower-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://supply-chain-control-tower-ifyiq2uqrthnrn7tk97xh9.streamlit.app/)

**Live Interactive Dashboard:** [Launch Supply Chain Control Tower](https://supply-chain-control-tower-ifyiq2uqrthnrn7tk97xh9.streamlit.app/)

An end-to-end supply chain analytics and decision-support platform combining SQL, Python, business intelligence, demand forecasting, and machine learning.

## Project Overview

The Supply Chain Operations Control Tower is designed to monitor operational performance, identify supply chain risks, analyze demand patterns, and support data-driven planning decisions.

The platform transforms historical supply chain transactions into actionable analytical insights through seven interactive dashboard modules.

## Project Highlights

| Metric | Result |
|---|---:|
| Order-line records analyzed | 180,519 |
| Unique orders | 65,752 |
| SQL analytical scripts | 13 |
| Python pipeline scripts | 18 |
| Interactive dashboard modules | 7 |
| Demand forecasting models | 16 |
| Predictive risk models compared | 9 |
| Forecast evaluation combinations | 63 |
| Relative forecasting error reduction | Approximately 39% |
| Top 20% risk prioritization precision | 98.14% |
| Automated quality assurance checks | 165/165 passed |
| Dashboard runtime smoke tests | 7/7 passed |

Model results represent historical, retrospective evaluations.

## Business Objectives

- Monitor supply chain performance through executive KPIs.
- Identify shipping delays and operational bottlenecks.
- Evaluate regional and product-level performance.
- Analyze sales, profitability, and product demand.
- Forecast future demand volumes.
- Identify orders at risk of late delivery.
- Support exception management and operational decision-making.
- Improve visibility into supply chain planning and risk.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Database | DuckDB |
| Business Analytics | SQL |
| Data Processing | Pandas, NumPy, PyArrow |
| Interactive Dashboard | Streamlit, Plotly |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Forecasting | Statsmodels, ARIMA, Exponential Smoothing |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Statistical Analysis | SciPy |
| Model Serialization | Joblib |
| Testing | Automated Quality Assurance and Runtime Tests |
| Environment Management | Conda, Pip |
| Version Control | Git, GitHub |
| Development Environment | VS Code |

## Dataset

The project uses the DataCo Smart Supply Chain dataset, containing historical supply chain transactions, product information, shipping records, and operational performance data.

**Source:** [DataCo Smart Supply Chain Dataset](https://data.mendeley.com/datasets/8gx2fvg2k6/5)

**Dataset Attribution:** Constante, F., Silva, F., & Pereira, A. (2019). DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS. Mendeley Data, Version 5.

**DOI:** https://doi.org/10.17632/8gx2fvg2k6.5

**Dataset License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

### Dataset Summary

| Metric | Value |
|---|---:|
| Order-line records | 180,519 |
| Unique orders | 65,752 |
| Non-canceled orders | 62,897 |
| Late orders | 36,048 |
| On-time or early orders | 26,849 |
| Canceled orders | 2,855 |

The original dataset is not redistributed in this repository to protect sensitive customer information.

Raw datasets, processed data, generated databases, and model artifacts remain local.

## System Architecture

```mermaid
flowchart TD
    A[Raw Supply Chain Data] --> B[Data Ingestion]
    B --> C[Data Cleaning and Validation]
    C --> D[DuckDB Analytical Database]
    D --> E[SQL Business Analytics]
    D --> F[Demand Forecasting]
    D --> G[Predictive Risk Modeling]
    F --> J[Forecast Evaluation and Monitoring]
    G --> K[Risk Scoring and Explainability]
    E --> H[Streamlit Control Tower]
    J --> H
    K --> H
    H --> I[Operational Decision Support]
```

## Dashboard Modules

### 1. Executive Overview

- Executive-level supply chain KPIs
- Total orders and order volume
- Delivery performance
- Cancellation rate
- Net sales and recorded profitability
- Operational performance monitoring

![Executive Overview](assets/screenshots/01_executive_overview.png)

### 2. Logistics Performance

- Shipping mode analysis
- Late delivery patterns
- Delivery performance monitoring
- Shipping delay analysis
- Operational bottleneck identification

![Logistics Performance](assets/screenshots/02_logistics_performance.png)

### 3. Regional Analysis

- Geographic performance comparison
- Regional delivery risks
- Market-level operational analysis
- Regional performance trends

![Regional Analysis](assets/screenshots/03_regional_analysis.png)

### 4. Product and Demand

- Product and category performance
- ABC classification
- Demand concentration
- Order quantity analysis
- Product demand trends

![Product and Demand](assets/screenshots/04_product_and_demand.png)

### 5. Financial Analysis

- Net sales analysis
- Recorded profitability
- Profit margin analysis
- Financial reconciliation
- Product and category financial performance

![Financial Analysis](assets/screenshots/05_financial_analysis.png)

### 6. Demand Forecasting

- Historical demand analysis
- Comparison of 16 forecasting models
- Moving-average baseline comparison
- Statistical and machine learning forecasting
- Walk-forward model evaluation
- Demand planning scenarios
- Forecast error monitoring
- Structural demand change identification
- Model explainability

![Demand Forecasting](assets/screenshots/06_demand_forecasting.png)

### 7. Predictive Risk Intelligence

- Late delivery classification
- Logistic regression baseline
- Random Forest and XGBoost models
- Risk-based order prioritization
- Order-level risk scoring
- Model performance evaluation
- SHAP explainability
- Risk monitoring
- Model governance

![Predictive Risk Intelligence](assets/screenshots/07_predictive_risk_intelligence.png)

## Key Analytical Findings

### Delivery Performance

- 57.31% of non-canceled orders were delivered late.
- 42.69% were delivered on time or early.
- Approximately 4.34% of all orders were canceled.

These findings highlight opportunities for exception monitoring, shipping performance analysis, and operational improvement.

### Financial Performance

| Metric | Result |
|---|---:|
| Recorded net sales | Approximately 31.64 million |
| Recorded profit | Approximately 3.81 million |
| Recorded profit margin | 12.03% |

Financial values reflect the historical dataset. Currency and accounting definitions require additional verification.

## Demand Forecasting Intelligence

The forecasting pipeline evaluates statistical, baseline, and machine learning approaches to support demand planning.

### Forecasting Summary

| Metric | Result |
|---|---:|
| Historical demand period | January 2015 to January 2018 |
| Historical days | 1,127 |
| Historical demand | 367,591 units |
| Models compared | 16 |
| Evaluation combinations | 63 |
| Walk-forward champion model | ARIMA (1,1,1) |
| Validation WAPE | 7.86% |
| Test WAPE | 28.64% |
| Test MAE | 19.62 units |

### Baseline Comparison

| Model | Test WAPE |
|---|---:|
| Moving-average baseline | Approximately 47% |
| Walk-forward ARIMA | Approximately 28.64% |

The ARIMA model achieved approximately 39% relative forecasting error reduction compared with the moving-average baseline in retrospective evaluation.

### Structural Demand Change

A significant structural change in historical order quantities was identified during October 2017.

This demonstrates the importance of:

- Monitoring changing demand patterns
- Detecting structural breaks
- Evaluating model stability
- Updating forecasting assumptions
- Using appropriate validation strategies

The underlying cause of the structural change has not been independently established.

Planning forecasts represent historical February–March 2018 scenarios rather than current demand forecasts.

## Predictive Risk Intelligence

The predictive risk pipeline evaluates classification models to identify orders with an elevated probability of late delivery.

### Champion Model Performance

| Metric | Result |
|---|---:|
| Champion model | XGBoost |
| Models compared | 9 |
| Test orders scored | 8,043 |
| ROC-AUC | 0.7782 |
| Average Precision | 0.8593 |
| F1 Score | 74.37% |
| Top 20% risk prioritization precision | 98.14% |
| Late orders captured in top 20% | 34.06% |
| Risk prioritization lift | Approximately 1.70x |

### Risk Segmentation

| Risk Level | Orders | Observed Late Rate |
|---|---:|---:|
| Critical | 1,233 | 100.00% |
| High | 1,813 | 82.79% |
| Medium | 2,336 | 40.63% |
| Low | 2,661 | 35.81% |

Risk segmentation demonstrates how predictive analytics can support exception-based operational prioritization.

### Model Explainability and Governance

The predictive risk module incorporates:

- SHAP-based feature importance
- Model performance comparison
- Risk segmentation
- Operational prioritization
- Model monitoring
- Model governance
- Feature availability considerations

Model performance depends substantially on shipping-related features.

Operational deployment would require verification that all model features are available at the intended prediction time.

The results do not establish actual prevented delivery delays or realized operational improvements.

## Project Structure

```text
supply-chain-control-tower/
├── .streamlit/
├── assets/
│   └── screenshots/
├── dashboard/
│   ├── views/
│   ├── app.py
│   ├── data_loader.py
│   └── styles.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── reports/
├── sql/
├── src/
├── tests/
├── .gitignore
├── README.md
├── requirements.txt
└── environment.yml
```

Generated datasets, databases, models, and reports are maintained locally and excluded from the source-only repository.

Local and empty directories may not appear in the GitHub repository until created during setup.

## Installation and Reproducibility

### 1. Environment Setup

Create the Conda environment from the project root:

```bash
conda env create -f environment.yml
conda activate supplychain
```

Verify dependency compatibility:

```bash
python -m pip check
```

The project was developed and tested using Python 3.12.16.

### 2. Dataset Preparation

Download the DataCo Smart Supply Chain dataset from:

https://data.mendeley.com/datasets/8gx2fvg2k6/5

Create the required local directories:

```bash
mkdir -p data/raw data/processed models reports
```

Place the following files inside `data/raw/`:

- DataCoSupplyChainDataset.csv
- DescriptionDataCoSupplyChain.csv

Raw data and generated analytical artifacts are intentionally excluded from the public repository.

### 3. Data Engineering Pipeline

```bash
python src/01_data_ingestion.py
python src/02_data_cleaning.py
python src/03_database_setup.py
```

### 4. SQL Business Analytics

Execute the analytical SQL scripts:

```bash
for f in sql/*.sql; do
    python src/04_run_sql.py "$(basename "$f")" || break
done
```

### 5. Demand Forecasting Pipeline

```bash
python src/05_demand_forecasting_preparation.py
python src/06_time_series_analysis.py
python src/07_baseline_forecasting.py
python src/08_statistical_forecasting.py
python src/09_xgboost_forecasting.py
python src/10_forecast_model_evaluation.py
python src/11_future_demand_forecasting.py
python src/12_forecast_visualization_export.py
```

### 6. Predictive Risk Intelligence Pipeline

```bash
python src/13_late_delivery_data_preparation.py
python src/14_late_delivery_feature_engineering.py
python src/15_baseline_logistic_regression.py
python src/16_tree_based_classification.py
python src/17_final_model_evaluation.py
```

### 7. Quality Assurance and Runtime Testing

```bash
python src/18_project_quality_assurance.py
python tests/test_dashboard_runtime.py
```

### 8. Launch the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal.

### Reproducibility Notes

- Execute scripts sequentially from the project root.
- Resolve any execution errors before continuing.
- Generated datasets, models, databases, and reports remain local.
- Model training time depends on available computing resources.
- All 14 pinned package versions match the development environment.
- The current development environment has passed dependency compatibility checks.
- Clean-environment, end-to-end reproducibility testing is pending.

## Quality Assurance

The project incorporates automated validation covering:

- Data completeness
- Data consistency
- Duplicate detection
- Business rule validation
- SQL output validation
- Financial reconciliation
- Forecasting evaluation
- Machine learning evaluation
- Sensitive column validation
- Dashboard runtime testing

### Final Automated Validation Results

| Test Suite | Result |
|---|---|
| Project quality assurance | 165/165 checks passed |
| Dashboard runtime smoke tests | 7/7 passed |
| Dependency compatibility | No broken requirements found |
| Pinned dependency verification | 14/14 matched |

Final automated regression testing is complete.
Clean-environment reproducibility testing and exhaustive manual dashboard interaction testing remain pending.

## Data Privacy and Security

The repository is designed for source-only publication.

The following artifacts are excluded through `.gitignore`:

- Raw and processed datasets
- Generated DuckDB databases
- Trained model artifacts
- Generated analytical reports
- Environment variables and credentials
- Python cache files
- Local virtual environments
- Temporary and system files

Preliminary source-code keyword scans and Git history checks have been completed.

These checks do not constitute an exhaustive security audit.

## Business Applications

The platform demonstrates analytical approaches relevant to:

- Supply Chain Analytics
- Demand Planning
- Supply Planning
- Inventory Planning
- Logistics Analytics
- Operations Management
- Supply Chain Risk Management
- Business Intelligence
- Predictive Analytics
- Exception Management

## Limitations

- The analysis is based on historical data rather than live operational systems.
- Forecasting and classification results represent retrospective evaluations.
- Structural changes in historical demand affect forecasting reliability.
- Forecasting performance may differ under future demand conditions.
- Predictive risk performance depends substantially on shipping-related features.
- Predictive models require additional validation before operational deployment.
- Financial values reflect recorded dataset measures rather than independently verified accounting results.
- Analytical findings do not represent realized business savings or actual prevented delivery delays.

## Future Enhancements

- Real-time ERP and supply chain data integration
- Automated exception alerts
- Inventory optimization models
- Supplier performance monitoring
- Scenario-based supply planning
- Advanced demand planning
- Automated model retraining
- Cloud deployment

## Project Status

Core analytical development, dashboard development,
documentation, and automated regression testing are complete.

### Final Validation Results

- Project quality assurance: 165/165 checks passed.
- Dashboard runtime testing: 7/7 pages passed.
- Runtime exceptions: 0.
- Dashboard error messages: 0.
- Dependency compatibility: Passed.
- Pinned dependency verification: 14/14 matched.
- Preliminary privacy and security review: Completed.

Clean-environment reproducibility testing and exhaustive
manual interaction testing remain pending.

This project is an independent historical supply chain
analytics case study and portfolio project.

## Author

**Areena**

Master of Science in Data Science  
George Washington University

Supply Chain Analytics | Demand Forecasting | SQL | Python | Business Intelligence | Machine Learning
