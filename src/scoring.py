"""
Đổi xác suất vỡ nợ (PD) thành điểm 300–850 để minh hoạ cách ngân hàng trình bày.

QUAN TRỌNG: đây là thang điểm MÔ PHỎNG theo kiểu scorecard, KHÔNG phải điểm FICO.
FICO là công thức độc quyền; ta chỉ mượn khoảng 300–850 cho dễ hiểu.

Công thức chuẩn của scorecard (log-odds tuyến tính):
    odds_good = (1 - PD) / PD
    score = offset + factor * ln(odds_good)
    factor = PDO / ln(2)            # PDO: cứ odds gấp đôi thì cộng PDO điểm
    offset = base_score - factor * ln(base_odds)
=> Điểm GIẢM đơn điệu khi PD tăng (hàm log đơn điệu), nên thứ tự xếp hạng khách
   hàng giữ nguyên như mô hình -> AUC không đổi. Cắt (clip) vào [300, 850] ở hai đầu.
"""
import numpy as np

SCORE_MIN, SCORE_MAX = 300, 850
DEFAULT_PARAMS = {'base_score': 650.0, 'base_odds': 30.0, 'pdo': 40.0}


def pd_to_score(pd_value, base_score=650.0, base_odds=30.0, pdo=40.0):
    p = np.clip(np.asarray(pd_value, dtype=float), 1e-6, 1 - 1e-6)
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    score = offset + factor * np.log((1 - p) / p)
    return np.clip(score, SCORE_MIN, SCORE_MAX)


def score_to_pd(score, base_score=650.0, base_odds=30.0, pdo=40.0):
    """Hàm ngược (bỏ qua phần bị clip) để quy đổi ngưỡng PD <-> ngưỡng điểm."""
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    odds_good = np.exp((np.asarray(score, dtype=float) - offset) / factor)
    return 1 / (1 + odds_good)


def decision_band(pd_value, reject_pd: float, review_pd: float) -> str:
    """Ba nhóm quyết định: Duyệt / Xem xét thủ công / Từ chối."""
    if pd_value >= reject_pd:
        return 'Từ chối'
    if pd_value >= review_pd:
        return 'Xem xét thủ công'
    return 'Duyệt'
