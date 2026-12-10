import ast, importlib.util
from pathlib import Path
import numpy as np
import torch
from runtime import GENEPT, UPSTREAM
from benchdata import get_case

def source_paths(method):
    if method == "Scouter":
        root=UPSTREAM / "Scouter" / "scouter"
        return [root / "_model.py", root / "_utils.py", root / "Scouter.py"]
    root=UPSTREAM / "scLAMBDA" / "sclambda"
    return [root / "networks.py", root / "model.py"]
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def native_objectives(path, method):
    nodes = ast.parse(path.read_text(encoding='utf-8-sig')).body
    if method == 'Scouter':
        keep = [x for x in nodes if isinstance(x, ast.FunctionDef) and x.name == 'gears_loss']
        name = 'gears_loss'
    else:
        cls = next(x for x in nodes if isinstance(x, ast.ClassDef) and x.name == 'Model')
        cls.body = [x for x in cls.body if isinstance(x, ast.FunctionDef)
                    and x.name in ('loss_function', 'loss_recon', 'loss_MINE')]
        keep = [cls]
        name = 'Model'
    ns = dict(torch=torch, np=np)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return ns[name]


def t(array):
    return torch.as_tensor(array, device='cuda')


class Fit:
    def __init__(self, method, key, budget):
        self.case = get_case(key, budget)
        self.tr = self.case['train']
        self.va = self.case['val']
        self.X = self.case['X']
        self.target = self.case['target']
        self.names = self.case['obs'].condition.to_numpy()
        self.batches = self.case['obs'].batch.astype(str).to_numpy()
        self.ctrl = self.tr[self.names[self.tr] == 'control']
        self.pools = {b: self.ctrl[self.batches[self.ctrl] == b] for b in sorted(set(self.batches[self.ctrl]))}
        assert self.target not in self.names[self.va]
        assert np.isfinite(self.X[np.r_[self.tr,self.va]]).all()
        held=np.setdiff1d(np.arange(len(self.names)),np.r_[self.tr,self.va])
        assert np.isnan(self.X[held]).all()
        with np.load(GENEPT) as archive:
            self.emb = {g:archive[g] for g in self.case['atoms']}
        self.gen = np.random.RandomState(MODELS[method].seed)


class ScouterFit:
    seed = 24
    cap = 40
    check_every = 1
    min_delta = .001

    def __init__(self, fit):
        self.fit = fit
        a = fit
        paths = source_paths('Scouter')
        model = load_module('author_scouter', paths[0]).ScouterModel
        self.loss = native_objectives(paths[1], 'Scouter')
        vocab = ['control'] + list(a.case['atoms'])
        lookup = {s: i for i, s in enumerate(vocab)}
        vec = np.stack([np.zeros(3072, np.float32)] + [a.emb[s] for s in vocab[1:]])
        labels = set(a.names[np.r_[a.tr, a.va]]) | {a.target}
        width = max(len(s.split('+')) for s in labels)
        self.tokens = {}
        for s in labels:
            ids = [lookup[i] for i in s.split('+')] if s != 'control' else []
            self.tokens[s] = np.asarray(ids + [0] * (width - len(ids)), dtype=np.int64)
        self.net = model(a.X.shape[1], torch.from_numpy(vec), (2048, 512),
                         64, (2048,), True, False, 0).cuda()
        self.opts = [torch.optim.Adam(self.net.parameters(), lr=.001)]
        self.scheds = [torch.optim.lr_scheduler.ExponentialLR(self.opts[0], gamma=.9)]
        self.train = a.tr[a.names[a.tr] != 'control']
        self.val = a.va[a.names[a.va] != 'control']
        self.mask = {s: np.flatnonzero(a.X[self.train[a.names[self.train] == s]].mean(0) != 0)
                     for s in set(a.names[self.train])}
        if set(a.names[self.val]) - set(self.mask):
            raise ValueError('A validation condition has no training nonzero mask.')
        self.pair = np.full(len(a.names), -1, 'int64')
        for rows, controls in ((self.train, a.tr), (self.val, a.va)):
            for b in sorted(set(a.batches[rows])):
                r = rows[a.batches[rows] == b]
                pool = controls[(a.batches[controls] == b) & (a.names[controls] == 'control')]
                assert len(pool), (b, 'no matched controls')
                self.pair[r] = a.gen.permutation(np.resize(pool, len(r)))

    def forward(self, rows, labels):
        ctrl = t(self.fit.X[rows])
        tokens = t(np.stack([self.tokens[s] for s in labels]))
        return self.net(tokens, ctrl), ctrl

    def run_batches(self, rows, training):
        a = self.fit
        self.net.train(training)
        losses = []
        stop = len(rows) - len(rows) % 256 if training else len(rows)
        with torch.set_grad_enabled(training):
            for j in range(0, stop, 256):
                rr = rows[j:j + 256]
                y, ctrl = self.forward(self.pair[rr], a.names[rr])
                loss = self.loss(y, t(a.X[rr]), ctrl, a.names[rr], self.mask, 0., .5)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite original Scouter loss')
                if training:
                    self.opts[0].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
                    self.opts[0].step()
                losses.append(loss.item())
        return float(np.mean(losses)), len(losses)

    def epoch(self):
        loss, updates = self.run_batches(self.fit.gen.permutation(self.train), True)
        self.scheds[0].step()
        return loss, updates

    def validate(self):
        loss, _ = self.run_batches(self.val, False)
        return loss

    def delta(self, pool, name):
        yy = [self.forward(pool[i:i+256], [name]*len(pool[i:i+256]))[0].cpu().numpy()
              for i in range(0, len(pool), 256)]
        return np.concatenate(yy).mean(0, dtype=np.float64) - self.fit.X[pool].mean(0, dtype=np.float64)

    def improved(self, val, best):
        return best is None or best - val > self.min_delta

    def stop(self, epoch, best_epoch):
        return epoch >= self.cap or epoch - best_epoch >= 5

MODELS = {"Scouter":ScouterFit}
