"""
zz_beyond_rwa.py -- static residual ZZ beyond the rotating-wave approximation (Table V).

Builds Eq. (1) in the full Fock space with all counter-rotating terms,
g (a^dag + a)(b^dag + b), and optionally a stray direct qubit-qubit coupling
g_d (b1^dag + b1)(b2^dag + b2). Dressed states are found by maximum overlap with the bare
|q1, 0...0, q2> states using a sparse shift-invert eigensolver. Lab frame, energies in GHz.
Writes results/zz_beyond_rwa.json. Run time: a few minutes.   Run:  python zz_beyond_rwa.py
"""
from pathlib import Path
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, json, sys, itertools
NU_F,G_F,G1,G2=7.169,0.118,0.135,0.144
def ops(dims):
    out=[]
    for k,d in enumerate(dims):
        a=sp.diags(np.sqrt(np.arange(1,d)),1,format='csr')
        o=sp.identity(1,format='csr')
        for j,dj in enumerate(dims): o=sp.kron(o, a if j==k else sp.identity(dj,format='csr'),format='csr')
        out.append(o)
    return out
def xi(n,rwa=True,gd=0.0,gd_rwa=True,alpha=-0.2,levels=3,photons=3,nu1=NU_F-0.6,nu2=NU_F-0.65):
    dims=[levels]+[photons]*n+[levels]; L=ops(dims); b1,b2,a=L[0],L[-1],L[1:-1]
    def cpl(x,y,g,r):  # coupling between modes x,y
        return g*(x.T@y+y.T@x) if r else g*(x+x.T)@(y+y.T)
    H=nu1*b1.T@b1+nu2*b2.T@b2+alpha/2*(b1.T@b1.T@b1@b1+b2.T@b2.T@b2@b2)
    for ai in a: H=H+NU_F*ai.T@ai
    for i in range(n-1): H=H+cpl(a[i],a[i+1],G_F,rwa)
    H=H+cpl(a[0],b1,G1,rwa)+cpl(a[-1],b2,G2,rwa)
    if gd: H=H+cpl(b1,b2,gd,gd_rwa)
    H=sp.csc_matrix(H)
    def idx(q1,q2):
        s=[q1]+[0]*n+[q2]; i=0
        for d,x in zip(dims,s): i=i*d+x
        return i
    E={}
    for (q1,q2),Eb in {(0,0):0,(1,0):nu1,(0,1):nu2,(1,1):nu1+nu2}.items():
        w,v=sla.eigsh(H,k=8,sigma=Eb-1e-3,which='LM',tol=1e-14)
        E[(q1,q2)]=w[int(np.argmax(np.abs(v[idx(q1,q2),:])**2))]
    return (E[(1,1)]+E[(0,0)]-E[(1,0)]-E[(0,1)])/4
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder

if __name__ == "__main__":
    res = {}
    for n in (2, 3, 4):           # check: the RWA version reproduces Table II
        print(f"RWA n={n}: {xi(n)*1e9:.4g} Hz", flush=True)
    for lv, ph in ((3, 3), (4, 3), (3, 4), (4, 4)):   # truncation check beyond RWA, n = 3
        print(f"non-RWA n=3, {lv} levels, {ph} photons: {xi(3, rwa=False, levels=lv, photons=ph)*1e9:.5g} Hz", flush=True)
    for n in (1, 2, 3, 4, 5):
        res[f"nonrwa_{n}"] = xi(n, rwa=False, levels=4, photons=3)
        print(f"non-RWA n={n}: {res[f'nonrwa_{n}']*1e9:.4g} Hz", flush=True)
    for gd in (0.01e-3, 0.1e-3, 1e-3):
        for n in (2, 3, 4, 5):
            k = f"gd{gd*1e6:g}kHz_{n}"
            res[k] = xi(n, rwa=False, gd=gd, gd_rwa=False, levels=4, photons=3)
            print(f"non-RWA + g_d={gd*1e3:g} MHz, n={n}: {res[k]*1e9:.4g} Hz", flush=True)
    json.dump(res, open(RESULTS / "zz_beyond_rwa.json", "w"), indent=1)
