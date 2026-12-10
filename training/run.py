"""Fit one method, one held target and one budget on a prepared triplet."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from fetch_sources import METHODS, verify

@contextmanager
def fold_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True, help="Prepared panel directory containing protocol/ and data/")
    p.add_argument("--case", required=True, help="E.g. GSE211862_Myod1")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--budget", choices=["zero","few10"], required=True)
    p.add_argument("--upstream", type=Path, required=True, help="Pinned checkouts from fetch_sources.py. NAM requires no downloads.")
    p.add_argument("--out", type=Path, required=True, help="Run root, one subdirectory per input panel")
    p.add_argument("--genept", type=Path, help="Ortholog-matched GenePT NPZ for Scouter and scLAMBDA")
    p.add_argument("--check", action="store_true", help="Read real data and load the method's adapter, without fitting")
    a=p.parse_args()
    panel=a.panel.resolve()
    output=a.out.resolve()/panel.name
    if not (panel/"protocol"/"frozen.json").is_file():
        p.error("Prepare the panel with protocol/prepare.py first.")
    manifest=json.loads((panel/"protocol"/"frozen.json").read_text(encoding="utf-8-sig"))
    if a.case not in manifest:
        p.error(f"Prepared cases: {', '.join(manifest)}")
    verify(a.method,a.upstream.resolve())
    if a.method in ("Scouter","scLAMBDA") and (not a.genept or not a.genept.is_file()):
        p.error("Use training/prepare_genept.py and supply --genept.")
    os.environ.update(TRIPLET_PANEL=str(panel),TRIPLET_OUTPUT=str(output),TRIPLET_UPSTREAM=str(a.upstream.resolve()),
                      OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",MPLBACKEND="Agg",WANDB_MODE="disabled")
    if a.genept:
        os.environ["TRIPLET_GENEPT"]=str(a.genept.resolve())
    cache=output/"cache"
    for var in ("MPLCONFIGDIR","KERAS_HOME","NUMBA_CACHE_DIR","TORCH_HOME","XDG_CACHE_HOME","TEMP","TMP","TMPDIR","CUDA_CACHE_PATH","HF_HOME"):
        dest=cache/var; dest.mkdir(parents=True,exist_ok=True);os.environ[var]=str(dest)
    if a.method in ("scLAMBDA","CellCap","NAM","SetTransformer","JanossyPooling","LatentAdditive"):
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    if a.method == "PerturbedVAE" and a.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import numpy as np
    import torch
    import benchdata
    if a.method in ("SAMS-VAE","CRADLE-VAE","Scouter","scDisInFact") and not torch.cuda.is_available():
        p.error(f"{a.method}: this benchmark uses CUDA. Install a CUDA-enabled Torch build and run on a compatible GPU.")
    if a.method in ("NAM","SetTransformer","JanossyPooling"):
        import sets
        def fit(): sets.fit_sets(a.method,a.case,a.budget,output/a.method/a.case/a.budget)
    elif a.method=="LatentAdditive":
        import latent
        def fit(): latent.fit(a.case,a.budget)
    elif a.method in ("scLAMBDA","Scouter"):
        import priors
        adapter=__import__("sclambda_adapter" if a.method=="scLAMBDA" else "scouter_adapter")
        def fit(): priors.run(a.method,a.case,a.budget)
    elif a.method=="PerturbedVAE":
        from fit_pvae import fit as fit_perturbedvae
        device = "cpu" if a.check or not torch.cuda.is_available() else "cuda"
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        def fit():
            fit_perturbedvae(panel, a.case, a.budget, a.upstream.resolve()/a.method,
                             output/a.method/a.case/a.budget, device, check=a.check)
    else:
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        if a.method=="CellCap":
            from fit_cellcap_long import run
            def fit(): run(a.case,a.budget)
        elif a.method=="scDisInFact":
            from fit_scdis_long import fit as native_fit
            def fit(): native_fit(a.case,a.budget)
        else:
            from fit_native_vae import fit as native_fit
            def fit(): native_fit(a.method,a.case,a.budget)
    if a.check:
        c=benchdata.get_case(a.case,a.budget)
        assert len(c["atoms"])==3 and len(c["genes"])==2000
        assert c["obs"].iloc[c["val"]].condition.ne(c["target"]).all()
        n=int(c["obs"].iloc[c["train"]].condition.eq(c["target"]).sum())
        assert bool(n)==(a.budget=="few10")
        if a.method in ("NAM","SetTransformer","JanossyPooling"):
            torch.manual_seed(42)
            model,_,_,measure,_=sets.make_training(a.method,c)
            print("Initial non-target validation RMSE",measure())
        if a.method in ("scLAMBDA","Scouter"):
            prepared=adapter.Fit(a.method,a.case,a.budget)
            assert len(prepared.emb)==3
            model=adapter.MODELS[a.method](prepared)
        if a.method=="PerturbedVAE":
            fit()
        if a.method=="SAMS-VAE":
            sys.path.insert(0,str(a.upstream.resolve()/a.method))
            from sams_vae.models.sams_vae import SAMSVAEModel,SAMSVAECorrelatedNormalGuide
        if a.method=="CRADLE-VAE":
            from cradle_adapter import cradle_imports
            cradle_imports()
        print(a.method,a.case,a.budget,"train",len(c["train"]),"validation",len(c["val"]),"visible target singles",n,"checks passed")
        return
    with fold_lock(output/a.method/a.case/a.budget/"execution.lock"):
        fit()

if __name__=="__main__":
    main()
