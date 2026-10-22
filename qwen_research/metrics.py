"""Fixed scorers and explicit output contracts; never selected by an LLM."""
import re

METRICS = {
    'RMSE': ('regression', 'minimize', 'number'),
    'MAE': ('regression', 'minimize', 'number'),
    'R2': ('regression', 'maximize', 'number'),
    'Macro F1': ('classification', 'maximize', 'label'),
    'Weighted F1': ('classification', 'maximize', 'label'),
    'ROC-AUC': ('classification', 'maximize', 'probability'),
    'LogLoss': ('classification', 'minimize', 'probability'),
}
PATTERNS = {
    'RMSE': r'\bRMSE\b', 'MAE': r'\bMAE\b', 'R2': r'\bR(?:2|\^2|²)(?!\w)',
    'Macro F1': r'\bMacro\s*F1\b|average\s*=\s*[\'"]macro',
    'Weighted F1': r'\bWeighted\s*F1\b|average\s*=\s*[\'"]weighted',
    'ROC-AUC': r'\bROC[-_\s]*AUC\b', 'LogLoss': r'\blog[-_\s]*loss\b',
}


def detect_metric(text):
    section = re.split(r'(?im)^##\s+(?:формат|output)', text)[0]
    # An explicitly named primary metric takes precedence over diagnostics.
    primary = re.findall(r'(?im)^.*(?:основная\s+метрика|primary\s+metric)[^\n]*', section)
    source = '\n'.join(primary) if primary else section
    if not primary:
        source = re.split(r'(?i)дополнительно|supplementary', source)[0]
    found = [name for name, pattern in PATTERNS.items() if re.search(pattern, source, re.I)]
    if len(found) != 1:
        raise ValueError('Task metric is unsupported or ambiguous; specify one primary metric')
    return found[0]


def score_metric(metric, truth, prediction, *, classes=None):
    import numpy as np
    from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                                 f1_score, roc_auc_score, log_loss)
    if metric not in METRICS:
        raise ValueError('Unsupported metric')
    y, p = np.asarray(truth), np.asarray(prediction)
    if not len(y) or len(y) != len(p):
        raise ValueError('Prediction length differs from truth')
    if METRICS[metric][2] == 'probability':
        labels = [str(c) for c in classes] if classes is not None else []
        y = y.astype(str)
        if (len(labels) < 2 or len(set(labels)) != len(labels) or not set(y) <= set(labels)
                or p.shape != (len(y), len(labels)) or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6)):
            raise ValueError('Probabilities require explicit class order and normalized finite rows')
        # Encode labels to preserve the model's declared probability order.
        encoded = np.asarray([labels.index(v) for v in y])
        if metric == 'LogLoss':
            value = log_loss(encoded, p, labels=list(range(len(labels))))
        elif len(set(encoded)) != len(labels):
            raise ValueError('ROC-AUC is undefined when validation misses a class')
        elif len(labels) == 2:
            value = roc_auc_score(encoded, p[:, 1])
        else:
            value = roc_auc_score(encoded, p, multi_class='ovr', average='macro', labels=list(range(len(labels))))
    elif metric in ('Macro F1', 'Weighted F1'):
        value = f1_score(y, p, labels=classes, average='macro' if metric == 'Macro F1' else 'weighted', zero_division=0)
    else:
        if not np.isfinite(y.astype(float)).all() or not np.isfinite(p.astype(float)).all():
            raise ValueError('Numeric predictions must be finite')
        if metric == 'R2' and (len(y) < 2 or np.ptp(y.astype(float)) == 0):
            raise ValueError('R2 is undefined for constant or singleton validation targets')
        value = {'RMSE': lambda: np.sqrt(mean_squared_error(y, p)),
                 'MAE': lambda: mean_absolute_error(y, p),
                 'R2': lambda: r2_score(y, p)}[metric]()
    if not np.isfinite(value):
        raise ValueError('Metric is not finite')
    return float(value)


def output_contract(sample_columns, test_columns, target, kind, metric, classes=(), positive_class=None):
    ids = [c for c in sample_columns if c in test_columns]
    outputs = [c for c in sample_columns if c not in ids]
    if not ids or not outputs:
        raise ValueError('Need explicit ID and prediction columns in the template')
    form = METRICS[metric][2]
    mapping = {}
    if form != 'probability':
        if outputs != [target]:
            raise ValueError('Label/numeric template must have one target output column')
    else:
        labels = sorted(str(c) for c in classes)
        if len(labels) < 2:
            raise ValueError('Probability output needs at least two training classes')
        if len(outputs) == 1 and len(labels) == 2:
            positive = str(positive_class) if positive_class is not None else ('1' if labels == ['0', '1'] else None)
            if positive not in labels:
                raise ValueError('Single probability column needs an explicit positive class (or 0/1 labels)')
            mapping[outputs[0]] = positive
        else:
            # No guessing of p0/p1 indices: exact label names or prob_<label> only.
            for column in outputs:
                label = column if column in labels else column.removeprefix('prob_')
                if label not in labels or label in mapping.values():
                    raise ValueError('Probability columns must identify classes unambiguously')
                mapping[column] = label
            if set(mapping.values()) != set(labels):
                raise ValueError('Probability template must contain every class')
    return {'id_columns': ids, 'output_columns': outputs, 'prediction_kind': form,
            'probability_columns': mapping, 'metric': metric}


def fill_predictions(sample, model, frame, config, *, threads=None):
    kwargs = {} if threads is None else {'thread_count': threads}
    mapping = config.get('probability_columns', {})
    if mapping:
        probability = model.predict_proba(frame, **kwargs)
        classes = [str(c) for c in model.classes_]
        fill_probability_columns(sample, probability, classes, mapping)
    else:
        import numpy as np
        prediction = model.predict(frame, **kwargs).reshape(-1)
        if config.get('log_target'):
            prediction = np.expm1(prediction)
        sample[config['target']] = prediction.astype(str) if config['task_type'] == 'classification' else prediction
    return sample


def fill_probability_columns(sample, probabilities, classes, mapping):
    for column, label in mapping.items():
        sample[column] = probabilities[:, classes.index(label)]
    return sample


def submission_schema(sample_path, config, classes):
    from .submission import PredictionRule, SubmissionSchema
    mapping = config.get('probability_columns', {})
    outputs = config.get('output_columns', [config['target']])
    rule = (PredictionRule('probability') if mapping else PredictionRule('number')
            if config['task_type'] == 'regression' else PredictionRule('label', tuple(str(c) for c in classes)))
    return SubmissionSchema.from_sample(sample_path, id_columns=tuple(config['id_columns']),
        rules={c: rule for c in outputs}, probability_sum_columns=tuple(outputs) if len(mapping) > 1 else ())
