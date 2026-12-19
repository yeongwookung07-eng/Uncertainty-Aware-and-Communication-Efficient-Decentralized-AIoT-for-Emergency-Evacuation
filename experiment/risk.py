from pathlib import Path
from typing import NamedTuple
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'model'
RESULT = ROOT / 'experiment/result'
COLUMNS = ['temperature', 'smoke', 'risk_delta', 'age', 'loss', 'crowd', 'eta']


def features(values):
    x = np.asarray(values, dtype='float32')
    return np.column_stack((np.nan_to_num(x), np.isnan(x[:, 0])))


def predict(models, x):
    probabilities = np.array([model.predict_proba(x)[:, 1] for model in models])
    return probabilities.mean(axis=0), probabilities.std(axis=0)


class TabMRisk(NamedTuple):
    mean_risk: np.ndarray
    prediction_variance: np.ndarray


def tabm_risk(votes):
    """Population variance across the eight sigmoid probabilities per observation."""
    return TabMRisk(votes.mean(axis=1), votes.var(axis=1))


def tabular():
    from tabm import TabM
    return TabM.make(n_num_features=8, d_out=1, k=8, d_block=32, n_blocks=2, dropout=.1)


def train():
    import pandas as pd
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    torch.manual_seed(123)
    torch.set_num_threads(2)
    MODEL.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)

    def load(split):
        frame = pd.read_csv(ROOT / f'data/generated/{split}.csv.gz')
        return features(frame[COLUMNS]), frame.future_unsafe.to_numpy()

    x, y = load('train')
    rng = np.random.default_rng(42)
    models = []
    for _ in range(5):
        # Each contiguous block contains one complete scenario.
        idx = (rng.integers(1000, size=(1000, 1))*1200 + np.arange(1200)).ravel()
        model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=19,
                                               random_state=42, early_stopping=False)
        models.append(model.fit(x[idx], y[idx]))
    joblib.dump(models, MODEL / 'risk.joblib')
    print('risk saved', flush=True)
    mean, scale = torch.from_numpy(x.mean(0)), torch.from_numpy(x.std(0)).clamp_min(.0001)
    net = tabular()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004)
    inputs = (torch.from_numpy(x)-mean)/scale
    labels = torch.tensor(y, dtype=torch.float32)
    valid, target = load('validation')

    def probabilities(values):
        net.eval()
        with torch.no_grad():
            batches = ((torch.from_numpy(values)-mean)/scale).split(4096)
            return torch.cat([net(batch).sigmoid().squeeze(-1) for batch in batches]).numpy()

    best = float('inf')
    for epoch in range(8):
        net.train()
        for idx in torch.randperm(len(x)).split(4096):
            logits = net(inputs[idx]).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels[idx,None].expand_as(logits))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = brier_score_loss(target, probabilities(valid).mean(1))
        print(epoch, score, flush=True)
        if score < best:
            best = score
            torch.save((net.state_dict(), mean, scale), MODEL / 'tabm.pt')
    state, mean, scale = torch.load(MODEL / 'tabm.pt', weights_only=True)
    net.load_state_dict(state)
    rows = []
    for split, (values, truth) in [('validation', (valid,target)), ('test',load('test'))]:
        temp, smoke, slope, age, _, _, eta, missing = values.T
        last = np.where(missing, y.mean(), ((temp-20)/80+smoke)/2)
        ensemble = tabm_risk(probabilities(values))
        for name, (p, std) in {
            'last': (last, None), 'linear': (last+slope*(age+eta), None),
            'risk': predict(models,values), 'tabm': (ensemble.mean_risk, np.sqrt(ensemble.prediction_variance))
        }.items():
            p = p.clip(0,1)
            rows.append(dict(split=split, model=name, auc=roc_auc_score(truth,p),
                             ap=average_precision_score(truth,p), brier=brier_score_loss(truth,p),
                             mean_std=None if std is None else std.mean()))
    pd.DataFrame(rows).to_csv(RESULT / 'risk.csv', index=False)


if __name__ == '__main__':
    train()
