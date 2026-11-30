"""
Các chỉ số đánh giá cho bài toán chấm điểm tín dụng (phân lớp mất cân bằng ~8% vỡ nợ).

- ROC-AUC: xác suất mô hình xếp một khách xấu ngẫu nhiên cao hơn một khách tốt ngẫu nhiên.
- Gini = 2*AUC - 1: cách ngành ngân hàng hay báo cáo AUC (0 = ngẫu nhiên, 1 = hoàn hảo).
- KS = max |TPR - FPR|: khoảng cách lớn nhất giữa phân phối điểm của khách tốt và xấu.
- PR-AUC (average precision): nhạy với lớp hiếm, cho biết độ "sạch" của nhóm bị gắn cờ.
  Mốc ngẫu nhiên của PR-AUC = tỉ lệ vỡ nợ (~0.08), KHÔNG phải 0.5.
- F1 / Precision / Recall / Confusion matrix: phụ thuộc NGƯỠNG; ngưỡng phải chọn trên
  OOF rồi mới áp lên holdout, không được chọn trên holdout (sẽ lạc quan).
"""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)


def gini(y_true, y_score) -> float:
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks_statistic(y_true, y_score) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def best_f1_threshold(y_true, y_score) -> float:
    """Ngưỡng làm F1 lớn nhất (dùng trên OOF)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision_recall_curve trả về thresholds ngắn hơn precision/recall 1 phần tử
    return float(thresholds[np.argmax(f1[:-1])])


def cost_optimal_threshold(y_true, y_score, cost_fp: float, cost_fn: float):
    """
    Ngưỡng làm tổng chi phí nhỏ nhất.
    FP = từ chối nhầm khách tốt (mất lợi nhuận); FN = duyệt nhầm khách xấu (mất vốn).
    Thường cost_fn > cost_fp; tỉ lệ cụ thể là GIẢ ĐỊNH nghiệp vụ, phải nêu rõ trong báo cáo.
    """
    y_true = np.asarray(y_true)
    grid = np.unique(np.quantile(y_score, np.linspace(0.0, 1.0, 1001)))
    costs = []
    for t in grid:
        pred = y_score >= t
        fp = np.sum(pred & (y_true == 0))
        fn = np.sum(~pred & (y_true == 1))
        costs.append(cost_fp * fp + cost_fn * fn)
    best = int(np.argmin(costs))
    return float(grid[best]), grid, np.asarray(costs)


def evaluate(y_true, y_score, threshold: float) -> dict:
    """Toàn bộ chỉ số tại một ngưỡng cho trước."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, y_score)
    return {
        'auc': float(auc),
        'gini': float(2 * auc - 1),
        'ks': ks_statistic(y_true, y_score),
        'pr_auc': float(average_precision_score(y_true, y_score)),
        'threshold': float(threshold),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }
