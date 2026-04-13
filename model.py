import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class DataModel:
    """Handles data loading and preprocessing"""
    
    def __init__(self, filepath):
        self.data = pd.read_csv(filepath)
        self.X = None
        self.Y = None
        self.xTrain = None
        self.xTest = None
        self.yTrain = None
        self.yTest = None
    
    def get_data_summary(self):
        """Return data head and description"""
        return self.data.head(), self.data.describe()
    
    def get_fraud_analysis(self):
        """Analyze fraud vs valid transactions"""
        fraud = self.data[self.data['Class'] == 1]
        valid = self.data[self.data['Class'] == 0]
        
        outlier_fraction = len(fraud) / float(len(valid))
        fraud_count = len(self.data[self.data['Class'] == 1])
        valid_count = len(self.data[self.data['Class'] == 0])
        
        return {
            'fraud': fraud,
            'valid': valid,
            'outlier_fraction': outlier_fraction,
            'fraud_count': fraud_count,
            'valid_count': valid_count,
            'fraud_amount_stats': fraud.Amount.describe(),
            'valid_amount_stats': valid.Amount.describe()
        }
    
    def get_correlation_matrix(self):
        """Return correlation matrix"""
        return self.data.corr()
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """Split data into features and target, then train/test split"""
        self.X = self.data.drop(['Class'], axis=1)
        self.Y = self.data["Class"]
        
        xData = self.X.values
        yData = self.Y.values
        
        self.xTrain, self.xTest, self.yTrain, self.yTest = train_test_split(
            xData, yData, test_size=test_size, random_state=random_state
        )
