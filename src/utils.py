import os
import matplotlib.pyplot as plt
from src.config import PLOTS_DIR

def save_plot(filename: str, title: str = None):
    """Save the current plot and clear the figure"""
    if title:
        plt.title(title)
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Plot saved: results/plots/{filename}")

def print_section(title: str):
    print("\n" + "="*80)
    print(f" {title.upper()}")
    print("="*80)