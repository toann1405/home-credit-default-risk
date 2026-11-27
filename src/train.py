"""
Huấn luyện + đánh giá toàn bộ mô hình cho MỘT bộ đặc trưng (v1 hoặc v2).

Ví dụ:
    python -m src.train --tune --stacking --fs                       # tune cả LGBM + XGB
    python -m src.train --tune --tune-models xgb --n-trials-xgb 20 --stacking --fs
        # chỉ tune XGB, LGBM lấy từ best_params.json đã lưu (tiết kiệm ~70 phút)

Thiết kế đánh giá (để không "tự lừa mình"):
1. Tách 20% HOLDOUT (stratified) NGAY ĐẦU TIÊN, trước mọi quyết định. Holdout chỉ
   được dùng đúng 1 lần ở cuối. Danh sách ID holdout được lưu lại và dùng chung cho
   v1 và v2, nên so sánh ablation là trên cùng những khách hàng.
2. Mọi quyết định (bỏ cột thiếu nhiều, Optuna, chọn ngưỡng F1, chọn đặc trưng) chỉ
   dùng phần TRAIN 80%.
3. Optuna: 3-fold trên phần train, early stopping trên fold validation để chọn số cây.
   Early stopping làm điểm tuning hơi lạc quan, nhưng điểm này chỉ để CHỌN tham số;
   điểm báo cáo là 5-fold OOF với số cây cố định + holdout chưa đụng tới.
4. Một vòng 5-fold duy nhất cho mỗi mô hình -> vừa có điểm từng fold vừa có dự đoán
   out-of-fold (OOF) để vẽ ROC/KS và chọn ngưỡng ở notebook 06.
"""
import argparse
import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src import config
from src.metrics import best_f1_threshold, evaluate
from src.pipelines import (CategoryAligner, CleanNumeric, make_linear_pipeline,
                           make_tree_pipeline, to_category)
from src.run_features import setup_logger

warnings.filterwarnings('ignore', category=UserWarning)
MISSING_THRESHOLD = 0.6
MAX_TREES = 5000          # trần số cây khi tuning; early stopping sẽ dừng sớm hơn
EARLY_STOP = 100


# ----------------------------------------------------------------------------------
# Dữ liệu
# ----------------------------------------------------------------------------------
def load_split(version: str, log):
    df = pd.read_parquet(config.processed_path('train', version))
    log.info('Loaded train %s shape=%s', version, df.shape)

    # Holdout dùng chung cho mọi phiên bản đặc trưng (lưu ở ARTIFACTS_DIR gốc)
    holdout_file = config.ARTIFACTS_DIR / 'holdout_ids.json'
    if holdout_file.exists():
        hold_ids = set(json.loads(holdout_file.read_text()))
        is_hold = df[config.ID_COL].isin(hold_ids).to_numpy()
        log.info('Reused holdout ids (%d rows)', is_hold.sum())
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_STATE)
        _, hold_idx = next(sss.split(df, df[config.TARGET]))
        is_hold = np.zeros(len(df), dtype=bool)
        is_hold[hold_idx] = True
        holdout_file.write_text(json.dumps(df.loc[is_hold, config.ID_COL].tolist()))
        log.info('Created holdout ids (%d rows)', is_hold.sum())

    train, hold = df[~is_hold].reset_index(drop=True), df[is_hold].reset_index(drop=True)

    # Bỏ cột thiếu > 60%: tỉ lệ thiếu tính CHỈ trên phần train
    feats = [c for c in df.columns if c not in (config.TARGET, config.ID_COL)]
    miss = train[feats].isna().mean()
    dropped = miss[miss > MISSING_THRESHOLD].index.tolist()
    feats = [c for c in feats if c not in dropped]
    log.info('Dropped %d cols with missing > %.0f%% (train part only)', len(dropped), MISSING_THRESHOLD * 100)

    X_tr, X_ho = to_category(train[feats]), to_category(hold[feats])
    return (X_tr, train[config.TARGET].to_numpy(), train[config.ID_COL].to_numpy(),
            X_ho, hold[config.TARGET].to_numpy(), hold[config.ID_COL].to_numpy(), dropped)


# ----------------------------------------------------------------------------------
# Mô hình
# ----------------------------------------------------------------------------------
def lgbm(params, spw, n_jobs):
    # scale_pos_weight = (#tốt / #xấu): tăng trọng số lớp vỡ nợ hiếm để mô hình không bỏ qua nó
    # metric='auc': early stopping chỉ theo dõi AUC. Nếu để mặc định (logloss), logloss trên
    # validation xấu đi rất sớm vì scale_pos_weight đẩy xác suất lên -> dừng quá sớm, mô hình yếu.
    return lgb.LGBMClassifier(**params, scale_pos_weight=spw, subsample_freq=1, metric='auc',
                              random_state=config.RANDOM_STATE, n_jobs=n_jobs, verbose=-1)


def xgb(params, spw, n_jobs, **extra):
    return XGBClassifier(**params, scale_pos_weight=spw, tree_method='hist',
                         enable_categorical=True, eval_metric='auc',
                         random_state=config.RANDOM_STATE, n_jobs=n_jobs, **extra)


def build_models(best, spw, n_jobs):
    """Tất cả mô hình, mỗi cái là một Pipeline hoàn chỉnh (tiền xử lý nằm bên trong)."""
    return {
        'logreg': make_linear_pipeline(
            # class_weight='balanced': cân bằng lớp tương đương scale_pos_weight của cây boosting
            LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1), scale=True),
        'rf': make_linear_pipeline(
            RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=50,
                                   max_features='sqrt', class_weight='balanced',
                                   random_state=config.RANDOM_STATE, n_jobs=n_jobs), scale=False),
        'mlp': make_linear_pipeline(
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=10, max_iter=200,
                          random_state=config.RANDOM_STATE), scale=True),
        'xgb': make_tree_pipeline(xgb(best['xgb'], spw, n_jobs)),
        'lgbm': make_tree_pipeline(lgbm(best['lgbm'], spw, n_jobs)),
    }


# ----------------------------------------------------------------------------------
# Optuna (chỉ trên phần train)
# ----------------------------------------------------------------------------------
def _prep_fold(X_tr, X_va):
    """Fit bước làm sạch + cố định category trên fold train, áp cho fold val."""
    prep = Pipeline([('clean', CleanNumeric()), ('cats', CategoryAligner())]).fit(X_tr)
    return prep.transform(X_tr), prep.transform(X_va)


def tune(name, X, y, spw, n_trials, n_jobs, log):
    folds = list(StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE).split(X, y))
    prepared = [_prep_fold(X.iloc[tr], X.iloc[va]) for tr, va in folds]

    def objective(trial):
        if name == 'lgbm':
            params = {
                'n_estimators': MAX_TREES,
                'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.15, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 16, 128),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_samples': trial.suggest_int('min_child_samples', 20, 300),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.2, 0.9),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            }
        else:
            params = {
                'n_estimators': MAX_TREES,
                'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.15, log=True),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 30),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.2, 0.9),
                'gamma': trial.suggest_float('gamma', 0.0, 5.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            }
        scores, iters = [], []
        for k, ((tr, va), (Xtr, Xva)) in enumerate(zip(folds, prepared)):
            if name == 'lgbm':
                m = lgbm(params, spw, n_jobs)
                m.fit(Xtr, y[tr], eval_set=[(Xva, y[va])], eval_metric='auc',
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
                iters.append(m.best_iteration_)
            else:
                m = xgb(params, spw, n_jobs, early_stopping_rounds=EARLY_STOP)
                m.fit(Xtr, y[tr], eval_set=[(Xva, y[va])], verbose=False)
                iters.append(m.best_iteration + 1)
            scores.append(roc_auc_score(y[va], m.predict_proba(Xva)[:, 1]))
            # Pruning: nếu trung bình các fold đầu đã kém hơn trung vị các trial khác thì dừng sớm
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr('n_estimators', int(np.mean(iters)))
        return float(np.mean(scores))

    def progress(study, trial):
        log.info('[%s] trial %d %s value=%s best=%.5f params=%s n_est=%s', name, trial.number,
                 trial.state.name, None if trial.value is None else round(trial.value, 5),
                 study.best_value if study.best_trial else float('nan'), trial.params,
                 trial.user_attrs.get('n_estimators'))

    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    t = time.time()
    study.optimize(objective, n_trials=n_trials, callbacks=[progress])
    best = dict(study.best_params)
    best['n_estimators'] = study.best_trial.user_attrs['n_estimators']
    log.info('[%s] tuning done in %.1f min, best 3-fold AUC=%.5f, params=%s',
             name, (time.time() - t) / 60, study.best_value, best)
    return best, study


# ----------------------------------------------------------------------------------
# Vòng 5-fold + fit cuối + holdout
# ----------------------------------------------------------------------------------
def run_cv(models, X, y, folds, log):
    oof, fold_auc, cv_time = {}, {}, {}
    for name, model in models.items():
        t = time.time()
        pred = np.zeros(len(y))
        aucs = []
        for k, (tr, va) in enumerate(folds):
            m = clone(model).fit(X.iloc[tr], y[tr])
            pred[va] = m.predict_proba(X.iloc[va])[:, 1]
            aucs.append(roc_auc_score(y[va], pred[va]))
            log.info('[cv] %s fold %d AUC=%.5f (%.1fs)', name, k, aucs[-1], time.time() - t)
        oof[name], fold_auc[name], cv_time[name] = pred, aucs, time.time() - t
        log.info('[cv] %s mean AUC=%.5f ± %.5f, OOF AUC=%.5f, %.1f min', name, np.mean(aucs),
                 np.std(aucs), roc_auc_score(y, pred), cv_time[name] / 60)
    return oof, fold_auc, cv_time


def summarize(y_tr, oof, y_ho, hold_pred):
    """Ngưỡng F1 chọn trên OOF rồi áp nguyên cho holdout (không nhìn holdout)."""
    rows = {}
    for name in oof:
        thr = best_f1_threshold(y_tr, oof[name])
        rows[name] = {'oof': evaluate(y_tr, oof[name], thr),
                      'holdout': evaluate(y_ho, hold_pred[name], thr)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v2', choices=['v1', 'v2'])
    ap.add_argument('--tune', action='store_true')
    ap.add_argument('--params-from', default=None, help='lấy best_params.json của version khác')
    ap.add_argument('--n-trials', type=int, default=50)
    ap.add_argument('--n-trials-xgb', type=int, default=None,
                    help='số trial riêng cho XGB (mặc định = --n-trials); XGB chậm hơn LGBM ~2-3 lần')
    ap.add_argument('--tune-models', default='lgbm,xgb',
                    help='mô hình cần tune; mô hình còn lại lấy tham số từ best_params.json đã lưu')
    ap.add_argument('--n-jobs', type=int, default=6)
    ap.add_argument('--models', default='logreg,rf,mlp,xgb,lgbm')
    ap.add_argument('--stacking', action='store_true')
    ap.add_argument('--fs', action='store_true', help='thí nghiệm bỏ đặc trưng gain = 0')
    ap.add_argument('--smoke', action='store_true',
                    help='chạy thử nhanh trên 20k dòng, 2 trial (kiểm tra code, KHÔNG dùng số liệu)')
    args = ap.parse_args()
    if args.smoke:
        args.n_trials = 2

    config.ensure_dirs()
    out = config.artifacts_dir(args.version + ('_smoke' if args.smoke else ''))
    (out / 'models').mkdir(parents=True, exist_ok=True)
    log = setup_logger(f'train_{args.version}' + ('_smoke' if args.smoke else ''))
    t_all = time.time()
    timings = {}

    X_tr, y_tr, id_tr, X_ho, y_ho, id_ho, dropped = load_split(args.version, log)
    if args.smoke:
        X_tr, y_tr, id_tr = X_tr.iloc[:20000], y_tr[:20000], id_tr[:20000]
        X_ho, y_ho, id_ho = X_ho.iloc[:5000], y_ho[:5000], id_ho[:5000]
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    log.info('Train part %s, holdout %s, default rate train=%.4f, scale_pos_weight=%.3f',
             X_tr.shape, X_ho.shape, y_tr.mean(), spw)

    # ---- Tham số boosting
    if args.tune:
        to_tune = [m for m in ('lgbm', 'xgb') if m in args.tune_models.split(',')]
        best = {}
        if len(to_tune) < 2:
            # Mô hình không tune lại thì dùng tham số đã tune trước đó (cùng split, cùng holdout)
            src = config.artifacts_dir(args.params_from or args.version) / 'best_params.json'
            best = {k: v for k, v in json.loads(src.read_text()).items() if k not in to_tune}
            log.info('Reusing best params for %s from %s', list(best), src)
        for name in to_tune:
            n_trials = args.n_trials_xgb if (name == 'xgb' and args.n_trials_xgb) else args.n_trials
            t = time.time()
            best[name], study = tune(name, X_tr, y_tr, spw, n_trials, args.n_jobs, log)
            timings[f'optuna_{name}_min'] = (time.time() - t) / 60
            study.trials_dataframe().to_csv(out / f'optuna_{name}_trials.csv', index=False)
            # Lưu ngay sau mỗi mô hình để job bị dừng giữa chừng không mất kết quả tuning
            (out / 'best_params.json').write_text(json.dumps(best, indent=2))
    else:
        src = config.artifacts_dir(args.params_from or args.version) / 'best_params.json'
        best = json.loads(src.read_text())
        log.info('Loaded best params from %s', src)
    (out / 'best_params.json').write_text(json.dumps(best, indent=2))

    # ---- 5-fold
    folds = list(StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE).split(X_tr, y_tr))
    models = {k: v for k, v in build_models(best, spw, args.n_jobs).items()
              if k in args.models.split(',')}
    oof, fold_auc, cv_time = run_cv(models, X_tr, y_tr, folds, log)
    timings.update({f'cv5_{k}_min': v / 60 for k, v in cv_time.items()})

    # ---- Fit cuối trên toàn bộ phần train, chấm holdout đúng 1 lần
    hold_pred = {}
    for name, model in models.items():
        t = time.time()
        model.fit(X_tr, y_tr)
        hold_pred[name] = model.predict_proba(X_ho)[:, 1]
        joblib.dump(model, out / 'models' / f'{name}.joblib')
        timings[f'final_fit_{name}_min'] = (time.time() - t) / 60
        log.info('[final] %s holdout AUC=%.5f', name, roc_auc_score(y_ho, hold_pred[name]))

    # ---- Stacking rẻ: LogReg trên log-odds của OOF (LGBM + XGB)
    if args.stacking and {'lgbm', 'xgb'} <= set(oof):
        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        Z_tr = np.column_stack([logit(oof['lgbm']), logit(oof['xgb'])])
        Z_ho = np.column_stack([logit(hold_pred['lgbm']), logit(hold_pred['xgb'])])
        meta = LogisticRegression()
        # Điểm OOF của meta: lại cross-validate trên ma trận OOF, cùng các fold
        oof['stacking'] = cross_val_predict(meta, Z_tr, y_tr, cv=folds, method='predict_proba')[:, 1]
        meta.fit(Z_tr, y_tr)
        hold_pred['stacking'] = meta.predict_proba(Z_ho)[:, 1]
        joblib.dump(meta, out / 'models' / 'stacking_meta.joblib')
        log.info('[stacking] OOF AUC=%.5f holdout AUC=%.5f, coef=%s',
                 roc_auc_score(y_tr, oof['stacking']), roc_auc_score(y_ho, hold_pred['stacking']),
                 meta.coef_.round(3).tolist())

    # ---- Lưu kết quả
    fold_id = np.empty(len(y_tr), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    pd.DataFrame({config.ID_COL: id_tr, 'y': y_tr, 'fold': fold_id,
                  **{f'pred_{k}': v for k, v in oof.items()}}).to_parquet(out / 'oof_predictions.parquet', index=False)
    pd.DataFrame({config.ID_COL: id_ho, 'y': y_ho,
                  **{f'pred_{k}': v for k, v in hold_pred.items()}}).to_parquet(out / 'holdout_predictions.parquet', index=False)

    summary = summarize(y_tr, oof, y_ho, hold_pred)
    for name in fold_auc:
        summary[name]['cv_fold_auc'] = fold_auc[name]

    feature_names = list(X_tr.columns)
    (out / 'feature_names.json').write_text(json.dumps(feature_names, indent=1))
    (out / 'dropped_missing_cols.json').write_text(json.dumps(dropped, indent=1))
    if 'lgbm' in models:
        cats = models['lgbm'].named_steps['cats'].categories_
        (out / 'categorical_features.json').write_text(json.dumps(cats, indent=1, ensure_ascii=False))

    # ---- Thí nghiệm chọn đặc trưng rẻ: bỏ cột có gain = 0 trong LGBM cuối
    if args.fs and 'lgbm' in models:
        booster = models['lgbm'].named_steps['model'].booster_
        gain = pd.Series(booster.feature_importance('gain'), index=booster.feature_name())
        keep = [c for c, g in zip(feature_names, gain.values) if g > 0]
        log.info('[fs] %d/%d features with gain > 0', len(keep), len(feature_names))
        t = time.time()
        fs_model = {'lgbm_fs': make_tree_pipeline(lgbm(best['lgbm'], spw, args.n_jobs))}
        fs_oof, fs_auc, _ = run_cv(fs_model, X_tr[keep], y_tr, folds, log)
        fs_model['lgbm_fs'].fit(X_tr[keep], y_tr)
        fs_hold = fs_model['lgbm_fs'].predict_proba(X_ho[keep])[:, 1]
        fs_sum = summarize(y_tr, fs_oof, y_ho, {'lgbm_fs': fs_hold})
        fs_sum['lgbm_fs']['cv_fold_auc'] = fs_auc['lgbm_fs']
        fs_sum['lgbm_fs']['n_features'] = len(keep)
        summary.update(fs_sum)
        timings['fs_min'] = (time.time() - t) / 60

    timings['total_min'] = (time.time() - t_all) / 60
    (out / 'metrics_summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'timings.json').write_text(json.dumps(timings, indent=2))
    log.info('Timings (min): %s', {k: round(v, 1) for k, v in timings.items()})
    log.info('DONE train %s', args.version)


if __name__ == '__main__':
    main()
