"""Fitting rows are visible to the model. Held-out expression is loaded only for final scoring."""
from functools import lru_cache
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from runtime import PANEL
FOLDER = PANEL / "protocol"
specs = json.loads((FOLDER / "cases.json").read_text(encoding="utf-8-sig"))
CASES = list(specs)
BUDGETS = ("zero", "few10")

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4194304),b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


@lru_cache(maxsize=1)
def _base(key):
    c=specs[key]; src=Path(c['source'])
    obs=pd.read_csv(src/'obs.csv',keep_default_na=False)
    file=FOLDER/key/'rows.npz'
    frozen=json.loads((FOLDER/'frozen.json').read_text(encoding='utf-8'))
    assert digest(file)==frozen[key]['row_hash']
    with np.load(file) as f: rows={k:f[k] for k in f.files}
    expr=np.load(src/'log_expression.npy',mmap_mode='r')
    panel=rows['panel']; genes=pd.read_csv(src/'genes.csv',keep_default_na=False).iloc[panel].gene_symbol.astype(str).tolist()
    return c,obs,rows,expr,genes


def get_case(key,budget):
    assert key in CASES and budget in BUDGETS
    c,obs,rows,raw,genes=_base(key)
    kept=np.r_[rows[budget],rows['val']]
    # Obscure every excluded expression row. Barcode metadata remain available for indexing.
    X=np.full((len(obs),len(genes)),np.nan,dtype='float32')
    for chunk in np.array_split(kept,max(1,len(kept)//256)):
        X[chunk]=raw[np.ix_(chunk,rows['panel'])]
    return dict(X=X,obs=obs[['cell_id','condition','batch']].copy(),genes=genes,atoms=list(c['atoms']),target=c['target'],train=rows[budget].copy(),val=rows['val'].copy(),panel=rows['panel'].copy(),key=key,budget=budget)


def metric(p,y):
    p=np.asarray(p,dtype='float64'); y=np.asarray(y,dtype='float64')
    assert p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all()
    err=p-y; a=p-p.mean(); b=y-y.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(pearson=float((a@b)/den) if den>1e-12 else None, rmse=float(np.sqrt(np.mean(err**2))),mse=float(np.mean(err**2)),r2=float(1-(err@err)/(b@b)) if b@b>1e-12 else None,amplitude_ratio=float(np.linalg.norm(p)/np.linalg.norm(y)) if np.linalg.norm(y)>1e-12 else None)


def save_eval(key,budget,dict_by_batch,outdir):
    c,obs,rows,X,genes=_base(key)
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    preds={str(k):np.asarray(v,dtype='float64').reshape(-1) for k,v in dict_by_batch.items()}
    assert all(v.shape==(len(genes),) and np.isfinite(v).all() for v in preds.values())
    np.savez(out/'predictions_by_batch.npz',**preds)
    panel=rows['panel']
    def avg(row):
        return np.asarray(X[np.ix_(row,panel)],dtype='float64').mean(axis=0)
    train=rows[budget]
    def evaluate(signature,test):
        calculated=np.zeros(len(panel));truth=np.zeros_like(calculated)
        for b,n in obs.batch.iloc[test].value_counts().items():
            sub=test[obs.batch.iloc[test].values==b]
            ref=train[(obs.batch.iloc[train].values==b)&(obs.condition.iloc[train].values=='control')]
            assert len(ref)>0 and b in preds,(b,key)
            w=n/len(test)
            truth+=w*(avg(sub)-avg(ref)); calculated+=w*preds[b]
        np.savez_compressed(out/(signature+'_vectors.npz'),prediction=calculated,truth=truth)
        answer=metric(calculated,truth)
        top=np.argsort(-np.abs(truth),kind="stable")[:20]
        top_scores=metric(calculated[top],truth[top])
        answer.update(top20_pearson=top_scores["pearson"],top20_r2=top_scores["r2"])
        return answer
    result=dict(case=key,budget=budget,main=evaluate('paired',rows['test']),target_test=len(rows['test']),target_train=int(obs.condition.iloc[train].eq(c['target']).sum()),train=len(train),validation=len(rows['val']),evaluation_genes=len(genes))
    if budget=='zero':
        result.update(historical_all_target=evaluate('all_hidden',rows['all_hidden']),all_target_test=len(rows['all_hidden']))
    # Flat aliases for model scripts retrieving a metric for reporting after training.
    result.update(result['main'])
    write_json(out/'metrics.json',result)
    return result
