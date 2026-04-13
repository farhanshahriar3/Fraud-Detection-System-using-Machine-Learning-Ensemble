"""
Main entry point for Fraud Detection Analysis
MVC Architecture:
- Model: Handles data loading and preprocessing
- View: Manages visualization and output display
- Controller: Orchestrates the analysis workflow
"""

from model import DataModel
from view import DataView
from controller import FraudDetectionController


def main():
    # Initialize MVC components
    model = DataModel("creditcard.csv")
    view = DataView()
    controller = FraudDetectionController(model, view)
    
    # Run the analysis
    controller.run_analysis()


if __name__ == "__main__":
    main()
