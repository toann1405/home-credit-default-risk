"""
Chạy toàn bộ Feature Engineering v2 và lưu parquet (dùng cho job chạy nền có log).

Chạy:  python -m src.run_features
Log :  <OUTPUT_ROOT>/logs/features_v2.log

Vì sao là script thay vì chạy trong notebook?
Đọc ~1,7 GB CSV và aggregate hàng chục triệu dòng mất nhiều phút; chạy nền bằng
script thì có log theo thời gian thực, đóng Jupyter cũng không mất tiến trình.
Notebook 04 sẽ đọc lại kết quả để trình bày và kiểm tra.
"""
import gc
import logging
import shutil
import time

import pandas as pd

from src import config
from src.build_features import (aggregate_bureau, aggregate_installments, aggregate_pos_cash,
                                aggregate_previous, merge_features)


def setup_logger(name: str) -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        for h in (logging.FileHandler(config.LOGS_DIR / f'{name}.log', encoding='utf-8'),
                  logging.StreamHandler()):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return logger


def backup_v1(log):
    """Sao lưu parquet v1 cũ sang ổ output (không ghi đè file LFS trong repo)."""
    for split in ('train', 'test'):
        src = config.LEGACY_PROCESSED_DIR / f'{split}_engineered.parquet'
        dst = config.processed_path(split, 'v1')
        if not dst.exists():
            shutil.copy2(src, dst)
        log.info('v1 backup: %s (%.1f MB)', dst, dst.stat().st_size / 1e6)


def main():
    log = setup_logger('features_v2')
    t0 = time.time()
    backup_v1(log)

    raw = config.RAW_DIR
    tables = []

    # Đọc từng bảng phụ -> aggregate -> giải phóng RAM ngay (laptop 16 GB)
    steps = [
        ('bureau.csv', aggregate_bureau, {}),
        ('installments_payments.csv', aggregate_installments, {'version': 'v2'}),
        ('previous_application.csv', aggregate_previous, {}),
        ('POS_CASH_balance.csv', aggregate_pos_cash, {}),
    ]
    for fname, func, kwargs in steps:
        t = time.time()
        df = pd.read_csv(raw / fname)
        log.info('Loaded %s shape=%s', fname, df.shape)
        agg = func(df, **kwargs)
        del df
        gc.collect()
        log.info('Aggregated %s -> %s in %.1fs', fname, agg.shape, time.time() - t)
        tables.append(agg)

    for split in ('train', 'test'):
        app = pd.read_csv(raw / f'application_{split}.csv')
        merged = merge_features(app, tables, version='v2')
        assert len(merged) == len(app), f'{split}: số dòng bị thay đổi sau merge!'
        merged.to_parquet(config.processed_path(split, 'v2'), index=False)
        log.info('Saved %s v2 shape=%s', split, merged.shape)
        if split == 'train':
            train_cols = list(merged.columns)
        else:
            test_cols = list(merged.columns)
        del app, merged
        gc.collect()

    # Kiểm tra quan trọng: test phải có ĐÚNG các cột của train trừ TARGET (cùng thứ tự)
    expected = [c for c in train_cols if c != config.TARGET]
    assert test_cols == expected, 'Cột test khác cột train (trừ TARGET)!'
    log.info('Column check passed: test == train - TARGET (%d cols)', len(test_cols))
    log.info('DONE features v2 in %.1f min', (time.time() - t0) / 60)


if __name__ == '__main__':
    main()
