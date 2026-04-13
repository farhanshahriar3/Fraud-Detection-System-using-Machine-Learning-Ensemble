from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
from sklearn.ensemble import IsolationForest, RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np

class FraudDetectionController:
    """Controls the fraud detection workflow"""
    
    def __init__(self, model, view):
        self.model = model
        self.view = view
        self.classifier = None
        self.yPred = None
        self.scaler = StandardScaler()
    
    def run_analysis(self):
        """Execute the complete analysis pipeline"""
        # Display initial data
        data_head, data_describe = self.model.get_data_summary()
        self.view.display_data_info(data_head, data_describe)
        
        # Analyze fraud cases
        fraud_analysis = self.model.get_fraud_analysis()
        self.view.display_fraud_analysis(fraud_analysis)
        
        # Display correlation matrix
        corrmat = self.model.get_correlation_matrix()
        self.view.plot_correlation_heatmap(corrmat)
        
        # Prepare data for model training
        self.model.prepare_data()
        self._train_model()
        self._evaluate_model()
    
    def _train_model(self):
        """Train ensemble of fraud detection models"""
        # Scale the data for optimal performance
        xTrain_scaled = self.scaler.fit_transform(self.model.xTrain)
        xTest_scaled = self.scaler.transform(self.model.xTest)
        
        # Model 1: Isolation Forest (Anomaly Detection - Unsupervised)
        iso_forest = IsolationForest(contamination=0.001, random_state=42, n_jobs=-1)
        iso_forest.fit(xTrain_scaled)
        
        # Get Isolation Forest predictions
        iso_pred_raw = iso_forest.predict(xTest_scaled)
        iso_pred = (iso_pred_raw == -1).astype(int)  # Convert -1 (anomaly) to 1, 1 (normal) to 0
        iso_scores = iso_forest.score_samples(xTest_scaled)
        # Normalize scores to 0-1 range (lower score = more anomalous = more likely fraud)
        iso_proba = 1 / (1 + np.exp(iso_scores / 100))  # Sigmoid normalization
        
        # Model 2: Random Forest (Supervised Classification)
        rf_classifier = RandomForestClassifier(
            n_estimators=50,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        rf_classifier.fit(xTrain_scaled, self.model.yTrain)
        
        # Get Random Forest probabilities
        rf_proba = rf_classifier.predict_proba(xTest_scaled)[:, 1]  # Probability of fraud
        
        # Ensemble: Weighted average of probabilities
        # Random Forest gets higher weight (70%) as it's supervised and more reliable
        # Isolation Forest gets 30% weight for anomaly detection
        ensemble_proba = (0.3 * iso_proba) + (0.7 * rf_proba)
        
        # Convert probability to binary prediction (threshold = 0.5)
        self.yPred = (ensemble_proba >= 0.5).astype(int)
    
    def _evaluate_model(self):
        """Evaluate the model and display results"""
        metrics = {
            'accuracy': accuracy_score(self.model.yTest, self.yPred),
            'precision': precision_score(self.model.yTest, self.yPred, zero_division=0),
            'recall': recall_score(self.model.yTest, self.yPred, zero_division=0),
            'f1': f1_score(self.model.yTest, self.yPred, zero_division=0),
            'mcc': matthews_corrcoef(self.model.yTest, self.yPred)
        }
        
        self.view.display_metrics(metrics)
        
        # Plot confusion matrix
        conf_matrix = confusion_matrix(self.model.yTest, self.yPred)
        self.view.plot_confusion_matrix(conf_matrix)
