import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_gini_score(y_true, y_pred) -> float:
    """
    Hàm mẫu: Tính Gini Score từ AUC = 2*AUC - 1
    """
    auc = roc_auc_score(y_true, y_pred)
    return 2 * auc - 1

def plot_confusion_matrix(y_true, y_pred_labels):
    """
    Hàm mẫu: Vẽ Confusion Matrix
    """
    cm = confusion_matrix(y_true, y_pred_labels)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.show()
