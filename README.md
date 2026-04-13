# Fraud Detection System using Machine Learning Ensemble

## Project Overview & Architecture
This production-ready fraud detection application combines an MVC architecture with a hybrid machine learning ensemble to identify fraudulent credit card transactions with 99.93% accuracy and 83.67% recall. The **Model-View-Controller pattern** ensures clean separation of concerns: the Model layer handles data loading and preprocessing, the View layer manages visualizations including correlation heatmaps and confusion matrices, and the Controller layer orchestrates the ML pipeline. The system leverages two complementary algorithms through weighted probability averaging—**Isolation Forest (30% weight)** detects anomalies in transaction patterns, identifying unusual transactions that deviate from normal behavior, while **Random Forest (70% weight)** serves as a supervised classifier with 50 estimators and balanced class weighting, learning specific fraud characteristics from labeled historical data. This ensemble strategy achieves superior performance with 75.93% precision, 83.67% recall, and 0.7967 Matthews Correlation Coefficient, significantly outperforming single-model approaches.

## Dataset & Implementation
Built on the Credit Card Fraud Detection Dataset containing 284,807 transactions with 30 anonymized PCA-transformed features, the system addresses realistic challenges of highly imbalanced data (99.83% legitimate, 0.17% fraudulent). StandardScaler normalization ensures optimal model performance. The application is developed using **Python 3.11, Scikit-learn, Pandas, NumPy, Matplotlib, and Seaborn**, providing comprehensive fraud analysis with transaction statistics, feature correlations, confusion matrix visualizations, and detailed evaluation metrics. Users simply execute `python main.py` to run the complete analysis pipeline, generating visualizations and performance metrics immediately. The modular, extensible codebase supports future enhancements including hyperparameter tuning via GridSearchCV, SMOTE sampling for handling class imbalance, feature importance analysis, real-time prediction APIs, and model persistence for production deployment. The project structure maintains clean organization with separate files for model logic, views, controllers, and the main entry point, making it ideal for both learning and production environments.

## Project Structure
```
fraud-detection/
├── main.py                      # Application entry point
├── model.py                     # Data model & preprocessing
├── view.py                      # Visualization & reporting
├── controller.py                # ML pipeline & ensemble
├── creditcard.csv               # Dataset
├── correlation_heatmap.png      # Output visualization
├── confusion_matrix.png         # Output visualization
└── README.md                    # Project documentation
```

## Installation

### Requirements
- Python 3.11+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

### Setup
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

Run the complete fraud detection analysis:
```bash
python main.py
```

### Output
The program generates:
- **Fraud Analysis Statistics**: Transaction counts, outlier fractions, amount details
- **Correlation Heatmap**: Feature correlation visualization (`correlation_heatmap.png`)
- **Confusion Matrix**: Classification performance matrix (`confusion_matrix.png`)
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, MCC

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 99.93% |
| Precision | 75.93% |
| Recall | 83.67% |
| F1-Score | 79.61% |
| Matthews Correlation Coefficient | 0.7967 |

## How It Works

### Data Processing
1. Load credit card transaction data
2. Separate features (X) from target class (Y)
3. Split into 80% training, 20% test data
4. Normalize features using StandardScaler

### Model Training
1. **Isolation Forest**: Trained on normalized data to detect anomalies
2. **Random Forest**: Trained with balanced class weights on labeled data
3. **Ensemble**: Combines predictions with 30/70 probability weighting

### Prediction
- Isolation Forest detects unusual transactions (anomaly score)
- Random Forest provides classification probability
- Weighted ensemble combines both approaches
- Decision threshold: 0.5 probability → fraud/legitimate classification

## Key Features
✅ High accuracy (99.93%) on imbalanced fraud data  
✅ Excellent recall (83.67%) - catches most fraudulent transactions  
✅ Good precision (75.93%) - minimizes false positives  
✅ Modular MVC architecture for maintainability  
✅ Comprehensive data analysis and visualization  
✅ Hybrid ensemble combining unsupervised + supervised learning  
✅ Easy to run with single command  

## Future Enhancements
- Cross-validation for robust model evaluation
- Hyperparameter tuning using GridSearchCV
- Feature importance analysis
- Real-time prediction API with Flask/FastAPI
- Model persistence (pickle/joblib serialization)
- SMOTE sampling for advanced class imbalance handling
- ROC curve and AUC analysis
- Production deployment with containerization (Docker)

## Technologies Used
- **Python 3.11** - Programming language
- **Scikit-learn** - Machine learning library
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib & Seaborn** - Data visualization

## License
MIT License

## Author
Created as a fraud detection ML project using ensemble methods.
