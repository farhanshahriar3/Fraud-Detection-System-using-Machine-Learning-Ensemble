# Dataset Instructions

## Credit Card Fraud Detection Dataset

The `creditcard.csv` file is **too large (143.84 MB)** for GitHub, so it must be downloaded separately.

### Download Options

#### Option 1: Kaggle (Recommended)
1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Sign in or create a free Kaggle account
3. Click **Download**
4. Place `creditcard.csv` in this project folder

#### Option 2: Direct Download (If you have the file)
- Simply copy `creditcard.csv` to the project root directory

### Expected File Structure
```
fraud-detection/
├── creditcard.csv          ← Place the dataset file here
├── main.py
├── model.py
├── view.py
├── controller.py
├── README.md
└── ...
```

### Run the Project
Once the CSV file is in place:
```bash
python main.py
```

### About the Dataset
- **Size**: ~143 MB (too large for GitHub)
- **Records**: 284,807 credit card transactions
- **Features**: 30 anonymized features (V1-V28) + Amount + Time
- **Target**: Class (0=legitimate, 1=fraudulent)
- **Imbalance**: 99.83% legitimate, 0.17% fraudulent
- **Source**: Kaggle, courtesy of ULB (Université Libre de Bruxelles)
