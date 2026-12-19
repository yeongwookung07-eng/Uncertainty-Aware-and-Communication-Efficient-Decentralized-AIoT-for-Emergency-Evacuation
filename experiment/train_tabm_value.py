"""Train a TabM regressor on paired message interventions."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ndcg_score
from tabm import TabM

from experiment.risk import ROOT, MODEL, RESULT
from experiment.value import COLUMNS


def network():
    return TabM.make(n_num_features=len(COLUMNS), d_out=1, k=8,
                     d_block=32, n_blocks=2, dropout=.1)


class TabMValue:
    def __init__(self):
        state, self.mean, self.scale = torch.load(MODEL / 'tabm_value.pt', weights_only=True)
        self.net = network()
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def predict(self, values):
        x = torch.as_tensor(np.asarray(values), dtype=torch.float32)
        return self.net((x-self.mean)/self.scale).mean(dim=1).flatten().numpy()


def load(split):
    data = pd.read_csv(ROOT / f'data/generated/counterfactual_{split}.csv.gz')
    data = data.sort_values('scenario', kind='stable')
    if not data.groupby('scenario').size().eq(12).all():
        raise ValueError('Expected 12 candidate messages per scenario')
    return torch.tensor(data[COLUMNS].values, dtype=torch.float32), data.value.to_numpy()


def metrics(truth, scores):
    gains = truth.clip(min=0).reshape(-1, 12)
    useful = gains.max(axis=1) > 0
    ranking = scores.reshape(-1, 12)
    return dict(positive_groups=int(useful.sum()),
                ndcg3=ndcg_score(gains[useful], ranking[useful], k=3),
                mae=np.abs(truth-scores).mean())


def train():
    torch.manual_seed(123)
    torch.set_num_threads(2)
    x, y = load('train')
    valid, target = load('validation')
    mean, scale = x.mean(0), x.std(0).clamp_min(.0001)
    inputs = (x-mean)/scale
    labels = torch.tensor(y, dtype=torch.float32)
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    best = -1
    for epoch in range(30):
        net.train()
        for idx in torch.randperm(len(inputs)).split(512):
            outputs = net(inputs[idx]).squeeze(-1)
            loss = (outputs-labels[idx,None]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            scores = net((valid-mean)/scale).mean(1).flatten().numpy()
        score = metrics(target, scores)['ndcg3']
        if score > best:
            best = score
            best_epoch = epoch+1
            torch.save((net.state_dict(), mean, scale), MODEL / 'tabm_value.pt')
    model = TabMValue()
    rows = []
    for split in ('validation', 'test'):
        values, truth = load(split)
        rows.append(dict(split=split, epoch=best_epoch, **metrics(truth, model.predict(values))))
    report = pd.DataFrame(rows)
    report.to_csv(RESULT / 'tabm_value.csv', index=False)
    print(report)


if __name__ == '__main__':
    train()
