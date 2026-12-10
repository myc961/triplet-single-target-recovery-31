from pathlib import Path
import hashlib, json, pickle, importlib, argparse
import numpy as np

EXPECTED = "f6678397972a4635e98fb475c0f7dc28012bb20d9ed76b5feb9be74e0d04d8bf"
# MGI 1:1 first; for Pou5f1 the original MGI group contains POU5F1 and POU5F1B.
ORTHOLOGS = {mouse:mouse.upper() for mouse in ("Ascl1","Hnf1a","Maff","Myod1","Nfkb1","Pou5f1","Rel","Spi1","Stat1","Stat3")}
 
class ArrayOnlyUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        module=module.replace("numpy._core","numpy.core")
        if (module,name) in {("numpy.core.multiarray","_reconstruct"),("numpy.core.multiarray","scalar"),
                            ("numpy","ndarray"),("numpy","dtype"),("collections","OrderedDict"),
                            ("numpy.core.numeric","_frombuffer")}:
            return getattr(importlib.import_module(module),name)
        raise pickle.UnpicklingError("Unexpected serialized class: "+module+"."+name)

def main():
    p=argparse.ArgumentParser(description="Extract verified, published GenePT embeddings for the ten mouse targets.")
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    h=hashlib.sha256()
    with a.source.open("rb") as f:
        for block in iter(lambda:f.read(4194304),b""):
            h.update(block)
        if h.hexdigest()!=EXPECTED:
            raise ValueError("The selected file differs from the original training input.")
        f.seek(0)
        raw=ArrayOnlyUnpickler(f).load()
    result={m:np.asarray(raw[human],dtype=np.float32).reshape(3072) for m,human in ORTHOLOGS.items()}
    assert all(np.isfinite(x).all() and x.any() for x in result.values())
    a.destination.parent.mkdir(parents=True,exist_ok=True)
    with a.destination.open("wb") as out:
        np.savez_compressed(out,**result)
    print(len(result),"validated targets")

if __name__=="__main__":
    main()
