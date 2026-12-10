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
    return torch.as_tensor(array, device='cpu')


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


class LambdaFit:
    seed = 1234
    cap = 200
    check_every = 10

    def __init__(self, fit):
        self.fit = a = fit
        paths = source_paths('scLAMBDA')
        model = load_module('author_sclambda', paths[0]).Net
        self.net = model(x_dim=len(a.case['genes']), p_dim=3072, latent_dim=30,
                         hidden_dim=512, use_tg_coord=False).to('cpu')
        self.obj = native_objectives(paths[1], 'scLAMBDA')()
        self.obj.lambda_MI = 200
        self.obj.sigma_x_sq = 1
        self.ctrl_mean = a.X[a.ctrl].mean(0)
        labels = sorted(set(a.names[np.r_[a.tr, a.va]]) | {a.target})
        self.code = {s: i for i, s in enumerate(labels)}
        vec = [sum((a.emb[g] for g in s.split('+')), start=np.zeros(3072, np.float32))
               if s != 'control' else np.zeros(3072, np.float32) for s in labels]
        self.emb = t(np.stack(vec))
        self.x = t(a.X[a.tr] - self.ctrl_mean)
        self.codes = t(np.asarray([self.code[s] for s in a.names[a.tr]], dtype=np.int64))
        network = self.net
        ae = [p for module in (network.Encoder_x, network.Encoder_p, network.Decoder_x, network.Decoder_p)
              for p in module.parameters()]
        self.opts = [torch.optim.Adam(ae, lr=.0005),
                     torch.optim.Adam(network.MINE.parameters(), lr=.0005, weight_decay=.0001)]
        self.scheds = [torch.optim.lr_scheduler.StepLR(o, 30, gamma=.2) for o in self.opts]
        self.val_groups = []
        for name in sorted(set(a.names[a.va]) - {'control'}):
            segments = []
            for b in sorted(set(a.batches[a.va][a.names[a.va] == name])):
                group = a.va[(a.names[a.va] == name) & (a.batches[a.va] == b)]
                pool = a.pools[b]
                truth = a.X[group].mean(0, dtype=np.float64) - a.X[pool].mean(0, dtype=np.float64)
                segments.append((len(group), pool, truth))
            self.val_groups.append((name, segments))

    def epoch(self):
        a = self.fit
        net = self.net
        order = a.gen.permutation(len(a.tr))
        losses = []
        for j in range(0, len(order), 500):
            ix = order[j:j+500]
            x = self.x[ix]
            p = self.emb[self.codes[ix]].detach().requires_grad_(True)
            net.eval()
            grad = torch.autograd.grad(self.obj.loss_recon(x, net(x, p)[0]), p)[0]
            adv = p + .001 * torch.norm(p, dim=1, keepdim=True) * torch.sign(grad.detach())
            net.train()
            xhat, phat, mz, logvar, s = net(x, adv)
            randix = a.gen.randint(len(a.tr), size=len(ix))
            sm = net.Encoder_p(self.emb[self.codes[randix]])
            self.opts[1].zero_grad()
            mi = self.obj.loss_MINE(mz, s, sm, net.MINE)
            if not torch.isfinite(mi):
                raise ValueError('Non-finite original MINE objective')
            mi.backward(retain_graph=True)
            self.opts[1].step()
            self.opts[0].zero_grad()
            loss = self.obj.loss_function(x, xhat, p, phat, mz, logvar, s, sm, net.MINE)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite original scLAMBDA loss')
            loss.backward()
            self.opts[0].step()
            losses.append(loss.item())
        for sch in self.scheds:
            sch.step()
        return float(np.mean(losses)), len(losses)

    def delta(self, pool, name):
        a = self.fit
        x = t(a.X[pool] - self.ctrl_mean)
        cond = self.emb[self.code[name]].expand(len(x), -1)
        mean = self.net(x, cond)[0].cpu().numpy().mean(0, dtype=np.float64) + self.ctrl_mean
        return mean - a.X[pool].mean(0, dtype=np.float64)

    def validate(self):
        self.net.eval()
        values = []
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(5123)
            for name, segments in self.val_groups:
                pred = sum(n * self.delta(pool, name) for n, pool, truth in segments)
                truth = sum(n * target for n, pool, target in segments)
                values.append(np.corrcoef(pred, truth)[0,1])
        return float(np.mean(values))

    def improved(self, val, best):
        return best is None or val > best

    def stop(self, epoch, best_epoch):
        return epoch >= self.cap

MODELS = {"scLAMBDA":LambdaFit}
