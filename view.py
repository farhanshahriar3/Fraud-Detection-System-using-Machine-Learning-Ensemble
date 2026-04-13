import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

# Use non-interactive backend to prevent display issues
matplotlib.use('Agg')

class DataView:
    """Handles all visualization and display"""
    
    @staticmethod
    def display_fraud_analysis(fraud_analysis):
        """Display fraud analysis information"""
        print(f"Outlier Fraction: {fraud_analysis['outlier_fraction']}")
        print(f"Fraud Cases: {fraud_analysis['fraud_count']}")
        print(f"Valid Transactions: {fraud_analysis['valid_count']}")
        print("\nAmount details of the fraudulent transaction:")
        print(fraud_analysis['fraud_amount_stats'])
        print("\nDetails of valid transaction:")
        print(fraud_analysis['valid_amount_stats'])
    
    @staticmethod
    def display_data_info(data_head, data_describe):
        """Display initial data information"""
        print("Data Head:")
        print(data_head)
        print("\nData Description:")
        print(data_describe)
    
    @staticmethod
    def plot_correlation_heatmap(corrmat):
        """Plot correlation matrix heatmap"""
        try:
            fig = plt.figure(figsize=(12, 9))
            sns.heatmap(corrmat, vmax=.8, square=True)
            plt.title("Correlation Matrix Heatmap")
            plt.savefig('correlation_heatmap.png')
            plt.close()
            print("Correlation heatmap saved as 'correlation_heatmap.png'")
        except Exception as e:
            print(f"Error plotting correlation heatmap: {e}")
    
    @staticmethod
    def plot_confusion_matrix(conf_matrix):
        """Plot confusion matrix"""
        try:
            plt.figure(figsize=(8, 6))
            sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                        xticklabels=['Normal', 'Fraud'], 
                        yticklabels=['Normal', 'Fraud'])
            plt.title("Confusion Matrix")
            plt.xlabel("Predicted Class")
            plt.ylabel("True Class")
            plt.savefig('confusion_matrix.png')
            plt.close()
            print("Confusion matrix saved as 'confusion_matrix.png'")
        except Exception as e:
            print(f"Error plotting confusion matrix: {e}")
    
    @staticmethod
    def display_metrics(metrics):
        """Display model evaluation metrics"""
        print("\nModel Evaluation Metrics:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1']:.4f}")
        print(f"Matthews Correlation Coefficient: {metrics['mcc']:.4f}")
