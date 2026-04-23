import pickle
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
from sklearn.metrics import ConfusionMatrixDisplay
from src.utils import save_plot, print_section
from src.config import MODELS_DIR

def evaluate(final_model, X_test, y_test):
    print_section("MODEL EVALUATION")
    
    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)[:, 1]
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Show', 'No-Show'])
    disp.plot(cmap='Blues')
    save_plot('confusion_matrix.png', 'Confusion Matrix')
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Show', 'No-Show']))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], '--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    save_plot('roc_curve.png', 'ROC Curve')
    
    # Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(rec, prec)
    plt.figure()
    plt.plot(rec, prec, label=f'PR AUC = {pr_auc:.3f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    save_plot('precision_recall_curve.png', 'Precision-Recall Curve')
    
    print(" Evaluation completed. All plots saved in results/plots/")