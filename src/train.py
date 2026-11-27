"""
Huấn luyện + đánh giá toàn bộ mô hình trên bộ đặc trưng đã engineer.

Chạy (một lệnh duy nhất, chạy lại y hệt để tiếp tục nếu bị dừng giữa chừng):
    python -m src.train --fs
Mặc định: LightGBM dùng lại tham số đã tune trong best_params.json (không tune lại);
tune XGBoost bằng Optuna (20 trial) và Random Forest bằng RandomizedSearchCV (12 vòng).
Kiểm tra code nhanh (không dùng số liệu):
    python -m src.train --fs --smoke

Thiết kế đánh giá (để không "tự lừa mình"):
1. Tách 20% HOLDOUT (stratified) NGAY ĐẦU TIÊN, trước mọi quyết định. Danh sách ID
   holdout được lưu lại (artifacts/holdout_ids.json) để mọi lần chạy dùng đúng cùng
   một nhóm khách. Holdout chỉ dùng để chấm điểm, không dùng cho quyết định nào.
2. Mọi quyết định (bỏ cột thiếu nhiều, Optuna, chọn ngưỡng F1, chọn đặc trưng) chỉ
   dùng phần TRAIN 80%.
3. Optuna: 3-fold trên phần train, early stopping trên fold validation để chọn số cây.
   Early stopping làm điểm tuning hơi lạc quan, nhưng điểm này chỉ để CHỌN tham số;
   điểm báo cáo là 5-fold OOF với số cây cố định + holdout chưa đụng tới.
   Random Forest: RandomizedSearchCV, 3-fold stratified, scoring='roc_auc', tune
   trong toàn bộ Pipeline (tiền xử lý fit lại từng fold). Nếu best_params.json đã
   có khóa "rf" thì bỏ qua (muốn tune lại: xóa khóa đó).
4. Một vòng 5-fold duy nhất cho mỗi mô hình -> vừa có điểm từng fold vừa có dự đoán
   out-of-fold (OOF) để vẽ ROC/KS và chọn ngưỡng ở notebook 06.

Checkpoint (chạy lại không mất công):
- Mỗi mô hình xong (5-fold OOF + fit cuối + dự đoán holdout) được lưu ngay vào
  artifacts/<version>/checkpoints/<model>/ (oof.npy, holdout.npy, model.joblib,
  _DONE.json chứa metric từng fold + thời gian). Ghi vào thư mục tạm <model>.partial
  rồi mới đổi tên, nên job bị dừng giữa chừng không để lại checkpoint dở.
- Chạy lại: mô hình nào đã có _DONE.json (và khớp dữ liệu + tham số) thì bỏ qua.
  --no-resume để chạy lại tất cả mô hình.
- Optuna lưu study vào artifacts/<version>/optuna.db (SQLite): trial đã chạy không mất,
  chạy lại chỉ chạy nốt số trial còn thiếu. Muốn tune lại từ đầu: xoá optuna.db.
- Thí nghiệm chọn đặc trưng đọc mô hình LGBM từ checkpoint.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src import config
from src.metrics import best_f1_threshold, evaluate, ks_statistic
from src.pipelines import (CategoryAligner, CleanNumeric, make_linear_pipeline,
                           make_tree_pipeline, to_category)
from src.run_features import setup_logger

warnings.filterwarnings('ignore', category=UserWarning)
MISSING_THRESHOLD = 0.6
MAX_TREES = 5000          # trần số cây khi tuning; early stopping sẽ dừng sớm hơn
EARLY_STOP = 100
BASE_MODELS = ('lgbm', 'xgb', 'logreg', 'rf', 'mlp')   # thứ tự chạy: mô hình quan trọng trước
DONE_FILE = '_DONE.json'


# ----------------------------------------------------------------------------------
# Dữ liệu
# ----------------------------------------------------------------------------------
def load_split(version: str, log):
    df = pd.read_parquet(config.processed_path('train', version))
    log.info('Loaded train %s shape=%s', version, df.shape)

    # Danh sách ID holdout lưu một lần (artifacts/holdout_ids.json), mọi lần chạy dùng lại đúng nhóm này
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


# Tham số RF khi chưa tune. class_weight / random_state / n_jobs luôn gán cố định, không đưa vào tìm kiếm.
RF_DEFAULTS = {
    'n_estimators': 300,
    'max_depth': 12,
    'min_samples_leaf': 50,
    'max_features': 'sqrt',
}

# Không gian RandomizedSearchCV: tên có tiền tố bước 'model__' của Pipeline.
# n_iter=12, 3-fold -> 36 lần fit. Ngân sách chọn để thêm khoảng 20-35 phút trên 246k dòng
# (ước lượng từ smoke RF 20k: ~5,3 giây/fold với 300 cây; xem ghi chú trong tune_rf).
RF_SEARCH_SPACE = {
    'model__n_estimators': [100, 200, 300],
    'model__max_depth': [8, 10, 12, 16],
    'model__min_samples_leaf': [20, 50, 100, 200],
    'model__max_features': ['sqrt', 'log2', 0.3],
    'model__max_samples': [0.5, 0.7, 0.9],
}
RF_N_ITER = 12


def rf_estimator(params, n_jobs):
    """RF luôn class_weight='balanced', bootstrap=True (cần cho max_samples)."""
    skip = {'class_weight', 'random_state', 'n_jobs', 'verbose', 'bootstrap'}
    clean = {k: v for k, v in params.items() if k not in skip}
    return RandomForestClassifier(**clean, class_weight='balanced', bootstrap=True,
                                  random_state=config.RANDOM_STATE, n_jobs=n_jobs)


def build_models(best, spw, n_jobs):
    """Tất cả mô hình, mỗi cái là một Pipeline hoàn chỉnh (tiền xử lý nằm bên trong)."""
    models = {
        'logreg': make_linear_pipeline(
            # class_weight='balanced': cân bằng lớp tương đương scale_pos_weight của cây boosting
            LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1), scale=True),
        'rf': make_linear_pipeline(rf_estimator(best.get('rf', RF_DEFAULTS), n_jobs), scale=False),
        'mlp': make_linear_pipeline(
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=10, max_iter=200,
                          random_state=config.RANDOM_STATE), scale=True),
    }
    if 'xgb' in best:
        models['xgb'] = make_tree_pipeline(xgb(best['xgb'], spw, n_jobs))
    if 'lgbm' in best:
        models['lgbm'] = make_tree_pipeline(lgbm(best['lgbm'], spw, n_jobs))
    return models


# ----------------------------------------------------------------------------------
# Optuna (chỉ trên phần train)
# ----------------------------------------------------------------------------------
def _prep_fold(X_tr, X_va):
    """Fit bước làm sạch + cố định category trên fold train, áp cho fold val."""
    prep = Pipeline([('clean', CleanNumeric()), ('cats', CategoryAligner())]).fit(X_tr)
    return prep.transform(X_tr), prep.transform(X_va)


def tune(name, X, y, spw, n_trials, n_jobs, storage, log):
    """
    Optuna cho một mô hình boosting, study lưu trong SQLite (storage).
    Nếu study đã có trial từ lần chạy trước thì chỉ chạy nốt cho đủ n_trials.
    """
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
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        log.info('[%s] trial %d %s value=%s best=%s params=%s n_est=%s', name, trial.number,
                 trial.state.name, None if trial.value is None else round(trial.value, 5),
                 round(study.best_value, 5) if done else None, trial.params,
                 trial.user_attrs.get('n_estimators'))

    def open_study(seed):
        return optuna.create_study(study_name=name, storage=storage, load_if_exists=True,
                                   direction='maximize',
                                   sampler=optuna.samplers.TPESampler(seed=seed),
                                   pruner=optuna.pruners.MedianPruner(n_startup_trials=5))

    study = open_study(config.RANDOM_STATE)
    if study.trials:
        # Resume: đổi seed theo số trial đã có, nếu không sampler sẽ lặp lại đúng các bộ
        # tham số của những trial đầu (cùng seed) -> phí trial
        study = open_study(config.RANDOM_STATE + len(study.trials))
    finished = [t for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    remaining = max(0, n_trials - len(finished))
    log.info('[%s] Optuna study "%s": %d trial đã xong, chạy thêm %d (mục tiêu %d)',
             name, storage, len(finished), remaining, n_trials)
    t = time.time()
    if remaining:
        study.optimize(objective, n_trials=remaining, callbacks=[progress])
    best = dict(study.best_params)
    best['n_estimators'] = study.best_trial.user_attrs['n_estimators']
    log.info('[%s] tuning xong (lần chạy này %.1f phút), best 3-fold AUC=%.5f, params=%s',
             name, (time.time() - t) / 60, study.best_value, best)
    return best, study


def _jsonable(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def tune_rf(X, y, n_iter, n_jobs, log):
    """
    RandomizedSearchCV cho Random Forest, chỉ trên phần train (không đụng holdout).

    Tune cả Pipeline: mỗi fold fit lại impute/one-hot. class_weight='balanced' cố định.
    refit=False vì bước 5-fold OOF + fit cuối mới là đánh giá chính thức.
    """
    cv = StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        make_linear_pipeline(rf_estimator(RF_DEFAULTS, n_jobs), scale=False),
        param_distributions=RF_SEARCH_SPACE,
        n_iter=n_iter,
        scoring='roc_auc',
        cv=cv,
        random_state=config.RANDOM_STATE,
        n_jobs=1,          # RF đã dùng n_jobs; tránh chồng luồng
        refit=False,
        verbose=1,
    )
    log.info('[rf] RandomizedSearchCV n_iter=%d, 3-fold, space=%s', n_iter, RF_SEARCH_SPACE)
    t = time.time()
    search.fit(X, y)
    elapsed = (time.time() - t) / 60
    best = {k.split('__', 1)[1]: _jsonable(v) for k, v in search.best_params_.items()}
    log.info('[rf] RandomizedSearchCV xong trong %.1f phút, best 3-fold AUC=%.5f, params=%s',
             elapsed, search.best_score_, best)
    return best, search, elapsed


def resolve_params(args, out, X, y, spw, log):
    """
    Tham số: mô hình nằm trong --tune-models thì tune (Optuna cho LGBM/XGB, RandomizedSearchCV
    cho RF). LGBM/XGB nếu không tune thì BẮT BUỘC lấy từ best_params.json.
    RF: nếu best_params.json đã có khóa "rf" thì bỏ qua, không tìm lại.
    best_params.json được ghi lại ngay sau mỗi mô hình tune xong.
    """
    params_file = out / 'best_params.json'
    best = json.loads(params_file.read_text()) if params_file.exists() else {}
    to_tune = [m for m in args.tune_models.split(',') if m]
    trained = {m for m in args.models.split(',') if m}
    storage = f"sqlite:///{(out / 'optuna.db').as_posix()}"
    for name in ('lgbm', 'xgb'):
        if name not in to_tune:
            if name not in trained:
                continue
            if name not in best:
                raise SystemExit(f'Không có tham số {name} trong {params_file}. '
                                 f'Thêm {name} vào --tune-models để tune.')
            log.info('[params] %s: dùng lại tham số đã lưu trong %s', name, params_file)
            continue
        n_trials = args.n_trials_lgbm if name == 'lgbm' else args.n_trials_xgb
        best[name], study = tune(name, X, y, spw, n_trials, args.n_jobs, storage, log)
        study.trials_dataframe().to_csv(out / f'optuna_{name}_trials.csv', index=False)
        params_file.write_text(json.dumps(best, indent=2))

    if 'rf' in to_tune:
        if 'rf' in best:
            log.info('[params] rf: dùng lại tham số đã lưu trong %s (bỏ qua RandomizedSearchCV)',
                     params_file)
        else:
            best['rf'], search, elapsed = tune_rf(X, y, args.n_iter_rf, args.n_jobs, log)
            cvres = pd.DataFrame(search.cv_results_)
            cvres.insert(0, 'search_wall_min', elapsed)
            cvres.to_csv(out / 'rf_search_results.csv', index=False)
            params_file.write_text(json.dumps(best, indent=2))
    elif 'rf' in best:
        log.info('[params] rf: dùng lại tham số đã lưu trong %s', params_file)
    elif 'rf' in trained:
        log.info('[params] rf: dùng tham số mặc định %s', RF_DEFAULTS)

    log.info('[params] %s', best)
    return best


# ----------------------------------------------------------------------------------
# Checkpoint
# ----------------------------------------------------------------------------------
def fingerprint(*parts) -> str:
    """Mã băm ngắn của dữ liệu/tham số: checkpoint chỉ được dùng lại khi khớp."""
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def model_params(pipe) -> dict:
    """Tham số của bước mô hình (bỏ n_jobs/verbose: đổi số luồng không làm hỏng checkpoint)."""
    est = pipe.named_steps['model'] if hasattr(pipe, 'named_steps') else pipe
    skip = {'n_jobs', 'verbose', 'verbosity'}
    return {k: v for k, v in est.get_params().items() if k not in skip}


class Checkpoints:
    """
    artifacts/<version>/checkpoints/<model>/
        oof.npy, holdout.npy   dự đoán OOF (phần train) và holdout
        model.joblib           Pipeline đã fit trên toàn bộ phần train
        _DONE.json             dấu hoàn thành + fingerprint + metric từng fold + thời gian
    """

    def __init__(self, root: Path, resume: bool, log):
        self.root, self.resume, self.log = root, resume, log
        root.mkdir(parents=True, exist_ok=True)

    def load(self, name, fp):
        d = self.root / name
        done = d / DONE_FILE
        if not (self.resume and done.exists()):
            return None
        meta = json.loads(done.read_text(encoding='utf-8'))
        if meta.get('fingerprint') != fp:
            self.log.warning('[ckpt] %s: checkpoint không khớp dữ liệu/tham số hiện tại -> chạy lại', name)
            return None
        self.log.info('[ckpt] %s: đã có checkpoint (%s) -> bỏ qua', name, meta.get('finished_at'))
        return {'oof': np.load(d / 'oof.npy'), 'holdout': np.load(d / 'holdout.npy'),
                'meta': meta, 'model_path': d / 'model.joblib'}

    def save(self, name, fp, oof, holdout, model, meta):
        final, tmp = self.root / name, self.root / f'{name}.partial'
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        np.save(tmp / 'oof.npy', oof)
        np.save(tmp / 'holdout.npy', holdout)
        joblib.dump(model, tmp / 'model.joblib')
        meta = {**meta, 'fingerprint': fp, 'finished_at': time.strftime('%Y-%m-%d %H:%M:%S')}
        (tmp / DONE_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)          # đổi tên thư mục: checkpoint hoặc có đủ, hoặc không có
        self.log.info('[ckpt] %s: đã lưu %s', name, final)
        return {'oof': oof, 'holdout': holdout, 'meta': meta, 'model_path': final / 'model.joblib'}


# ----------------------------------------------------------------------------------
# Vòng 5-fold + fit cuối + holdout (mỗi mô hình một checkpoint)
# ----------------------------------------------------------------------------------
def fold_scores(y, p) -> dict:
    """Chỉ số không phụ thuộc ngưỡng cho một fold validation."""
    auc = roc_auc_score(y, p)
    return {'auc': float(auc), 'gini': float(2 * auc - 1), 'ks': ks_statistic(y, p),
            'pr_auc': float(average_precision_score(y, p)), 'n_val': int(len(y))}


def run_model(name, model, X_tr, y_tr, X_ho, folds, ckpt, fp, log, extra_meta=None):
    """5-fold OOF -> fit lại trên toàn bộ phần train -> dự đoán holdout -> checkpoint."""
    cached = ckpt.load(name, fp)
    if cached is not None:
        return cached
    t = time.time()
    oof = np.zeros(len(y_tr))
    per_fold = []
    for k, (tr, va) in enumerate(folds):
        m = clone(model).fit(X_tr.iloc[tr], y_tr[tr])
        oof[va] = m.predict_proba(X_tr.iloc[va])[:, 1]
        per_fold.append(fold_scores(y_tr[va], oof[va]))
        log.info('[cv] %s fold %d AUC=%.5f (%.1fs)', name, k, per_fold[-1]['auc'], time.time() - t)
    cv_min = (time.time() - t) / 60
    aucs = [f['auc'] for f in per_fold]
    log.info('[cv] %s mean AUC=%.5f ± %.5f, OOF AUC=%.5f, %.1f min', name, np.mean(aucs),
             np.std(aucs), roc_auc_score(y_tr, oof), cv_min)

    t = time.time()
    final = clone(model).fit(X_tr, y_tr)
    hold = final.predict_proba(X_ho)[:, 1].astype(float)   # XGB trả float32
    fit_min = (time.time() - t) / 60
    log.info('[final] %s fit %.1f min', name, fit_min)
    meta = {'model': name, 'fold_metrics': per_fold, 'cv_min': cv_min, 'final_fit_min': fit_min,
            'n_train': int(len(y_tr)), 'n_holdout': int(len(X_ho)), 'n_features': int(X_tr.shape[1]),
            **(extra_meta or {})}
    return ckpt.save(name, fp, oof, hold, final, meta)


def gain_selected_features(lgbm_pipe, feature_names):
    """Cột có gain > 0 trong LGBM cuối (fit trên phần train, KHÔNG dùng holdout)."""
    booster = lgbm_pipe.named_steps['model'].booster_
    # LightGBM có thể đổi ký tự đặc biệt trong tên cột -> ghép theo VỊ TRÍ (cùng thứ tự cột)
    gain = booster.feature_importance('gain')
    assert len(gain) == len(feature_names)
    return [c for c, g in zip(feature_names, gain) if g > 0]


def summarize(y_tr, y_ho, results):
    """Ngưỡng F1 chọn trên OOF rồi áp nguyên cho holdout (không nhìn holdout)."""
    rows = {}
    for name, r in results.items():
        thr = best_f1_threshold(y_tr, r['oof'])
        rows[name] = {'oof': evaluate(y_tr, r['oof'], thr),
                      'holdout': evaluate(y_ho, r['holdout'], thr),
                      'cv_fold_auc': [f['auc'] for f in r['meta']['fold_metrics']],
                      'cv_fold_metrics': r['meta']['fold_metrics']}
        if name == 'lgbm_fs':
            rows[name]['n_features'] = len(r['meta']['features'])
    return rows


def optuna_minutes(out, name):
    """Tổng thời gian các trial (đo thật) từ optuna_<name>_trials.csv, nếu có."""
    f = out / f'optuna_{name}_trials.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=['duration'])['duration']
    return float(pd.to_timedelta(d).dt.total_seconds().sum() / 60)


def rf_search_minutes(out):
    """Thời gian wall-clock của RandomizedSearchCV RF, lưu trong rf_search_results.csv."""
    f = out / 'rf_search_results.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f)
    if 'search_wall_min' in d.columns:
        return float(d['search_wall_min'].iloc[0])
    return float(((d['mean_fit_time'] + d['mean_score_time']) * 3).sum() / 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v2', help='nhãn nội bộ của bộ đặc trưng (tên file parquet)')
    ap.add_argument('--tune-models', default='xgb,rf',
                    help='mô hình cần tune: lgbm/xgb dùng Optuna, rf dùng RandomizedSearchCV; '
                         'còn lại lấy từ best_params.json (RF bỏ qua nếu đã có khóa rf)')
    ap.add_argument('--n-trials-lgbm', type=int, default=50)
    ap.add_argument('--n-trials-xgb', type=int, default=20)
    ap.add_argument('--n-iter-rf', type=int, default=RF_N_ITER,
                    help='số vòng RandomizedSearchCV cho RF (mặc định 12)')
    ap.add_argument('--n-jobs', type=int, default=6)
    ap.add_argument('--models', default=','.join(BASE_MODELS))
    ap.add_argument('--fs', action='store_true', help='thí nghiệm bỏ đặc trưng gain = 0 của LGBM')
    ap.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True,
                    help='bỏ qua mô hình đã có checkpoint (mặc định bật); --no-resume để chạy lại hết')
    ap.add_argument('--smoke', action='store_true',
                    help='chạy thử nhanh trên 20k dòng, 3 trial (kiểm tra code, KHÔNG dùng số liệu)')
    args = ap.parse_args()
    if args.smoke:
        args.n_trials_lgbm = args.n_trials_xgb = 3
        args.n_iter_rf = 2

    config.ensure_dirs()
    suffix = '_smoke' if args.smoke else ''
    out = config.artifacts_dir(args.version + suffix)
    (out / 'models').mkdir(parents=True, exist_ok=True)
    log = setup_logger(f'train_{args.version}{suffix}')
    log.info('START args=%s', vars(args))
    t_all = time.time()

    X_tr, y_tr, id_tr, X_ho, y_ho, id_ho, dropped = load_split(args.version, log)
    if args.smoke:
        X_tr, y_tr, id_tr = X_tr.iloc[:20000], y_tr[:20000], id_tr[:20000]
        X_ho, y_ho, id_ho = X_ho.iloc[:5000], y_ho[:5000], id_ho[:5000]
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    log.info('Train part %s, holdout %s, default rate train=%.4f, scale_pos_weight=%.3f',
             X_tr.shape, X_ho.shape, y_tr.mean(), spw)

    # ---- Tham số (LGBM dùng lại; XGB Optuna; RF RandomizedSearchCV, bỏ qua nếu đã có)
    best = resolve_params(args, out, X_tr, y_tr, spw, log)

    # ---- 5-fold + fit cuối + holdout, từng mô hình một checkpoint
    folds = list(StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE).split(X_tr, y_tr))
    feature_names = list(X_tr.columns)
    data_fp = fingerprint(id_tr.tobytes(), y_tr.tobytes(), id_ho.tobytes(), feature_names)
    ckpt = Checkpoints(out / 'checkpoints', args.resume, log)
    models = build_models(best, spw, args.n_jobs)
    results = {}
    for name in [m for m in args.models.split(',') if m]:
        fp = fingerprint(data_fp, name, model_params(models[name]))
        results[name] = run_model(name, models[name], X_tr, y_tr, X_ho, folds, ckpt, fp, log)

    # ---- Thí nghiệm chọn đặc trưng rẻ: bỏ cột có gain = 0 trong LGBM cuối (đọc từ checkpoint)
    if args.fs and 'lgbm' in results:
        keep = gain_selected_features(joblib.load(results['lgbm']['model_path']), feature_names)
        log.info('[fs] %d/%d features with gain > 0', len(keep), len(feature_names))
        fs_pipe = make_tree_pipeline(lgbm(best['lgbm'], spw, args.n_jobs))
        fp = fingerprint(data_fp, 'lgbm_fs', model_params(fs_pipe), keep)
        results['lgbm_fs'] = run_model('lgbm_fs', fs_pipe, X_tr[keep], y_tr, X_ho[keep], folds,
                                       ckpt, fp, log, extra_meta={'features': keep})

    # ---- Gom kết quả từ checkpoint thành các file notebook 05-07 và app đọc
    base = {k: v for k, v in results.items() if k != 'lgbm_fs'}
    fold_id = np.empty(len(y_tr), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    pd.DataFrame({config.ID_COL: id_tr, 'y': y_tr, 'fold': fold_id,
                  **{f'pred_{k}': v['oof'] for k, v in base.items()}}
                 ).to_parquet(out / 'oof_predictions.parquet', index=False)
    pd.DataFrame({config.ID_COL: id_ho, 'y': y_ho,
                  **{f'pred_{k}': v['holdout'] for k, v in base.items()}}
                 ).to_parquet(out / 'holdout_predictions.parquet', index=False)
    for name, r in results.items():
        dst = out / 'models' / f'{name}.joblib'
        shutil.copy2(r['model_path'], dst)
        log.info('[holdout] %s AUC=%.5f', name, roc_auc_score(y_ho, r['holdout']))

    summary = summarize(y_tr, y_ho, results)
    (out / 'metrics_summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'feature_names.json').write_text(json.dumps(feature_names, indent=1))
    (out / 'dropped_missing_cols.json').write_text(json.dumps(dropped, indent=1))
    if 'lgbm' in results:
        cats = joblib.load(results['lgbm']['model_path']).named_steps['cats'].categories_
        (out / 'categorical_features.json').write_text(json.dumps(cats, indent=1, ensure_ascii=False))

    timings = {}
    for name in ('lgbm', 'xgb'):
        m = optuna_minutes(out, name)
        if m is not None:
            timings[f'optuna_{name}_min'] = m
    rf_min = rf_search_minutes(out)
    if rf_min is not None:
        timings['rf_search_min'] = rf_min
    for name, r in results.items():
        timings[f'cv5_{name}_min'] = r['meta']['cv_min']
        timings[f'final_fit_{name}_min'] = r['meta']['final_fit_min']
    timings['this_run_total_min'] = (time.time() - t_all) / 60
    (out / 'timings.json').write_text(json.dumps(timings, indent=2))
    log.info('Timings (min): %s', {k: round(v, 1) for k, v in timings.items()})
    log.info('DONE train %s', args.version + suffix)


if __name__ == '__main__':
    main()
