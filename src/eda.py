import pandas as pd
from scipy.stats import chi2_contingency
import seaborn as sns
import matplotlib.pyplot as plt
from src.utils import save_plot, print_section

def perform_eda(train_data):
    print_section("EXPLORATORY DATA ANALYSIS")
    
    # Chi-square tests
    for col in ['GENDER', 'ALCOHOLISM', 'SMS_RECEIVED']:
        table = pd.crosstab(train_data[col], train_data['NO-SHOW'])
        _, p, _, _ = chi2_contingency(table)
        status = "(Significant)" if p < 0.05 else "(Not significant)"
        print(f"→ {col} vs NO-SHOW: p-value = {p:.4f} {status}")
    
    # Class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='NO-SHOW', data=train_data)
    plt.title('Class Distribution - NO SHOW')
    save_plot('class_distribution.png')
    
    print("EDA completed.")