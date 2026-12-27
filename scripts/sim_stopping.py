"""How many review pages are enough? Simulates hotels with a known trust score and compares
a fixed 6-page read with stopping once the score is clearly on one side of the cut-offs.
Backs MIN_CONFIDENT_N / CONFIDENCE_Z in summarizer.py and MAX_PAGES in the extension.
Assumes independent reviews; the site's own sort order is a separate bias.

Run:  python3 scripts/sim_stopping.py
"""
import numpy as np

rng=np.random.default_rng(0); HI,LO=82,65; H=6000
def lvl(t): return np.where(t>=HI,2,np.where(t>=LO,1,0))
# ~9 of 10 reviews per page long enough to judge; big hotel (independent draws); 12% uncertain
def sim(trust):
    u=min(.12,2*min(trust,1-trust)); r=trust-u/2
    x=rng.random((H,180)); s=np.where(x<r,1.,np.where(x<r+u,.5,0.))
    c=s.cumsum(1); c2=(s**2).cumsum(1); n=np.arange(1,181)
    m=c/n; sd=np.sqrt(np.maximum(c2/n-m*m,0)*n/np.maximum(n-1,1))
    return 100*m,100*sd/np.sqrt(n)
def rule(m,se,z,lo_pages,cap):
    done=np.zeros(H,bool); at=np.full(H,cap)
    for p in range(lo_pages,cap):
        t,e=m[:,p*9-1],np.maximum(se[:,p*9-1],100*.5/(p*9))
        ok=(np.minimum(abs(t-HI),abs(t-LO))>z*e)&~done
        at[ok]=p; done|=ok
    return at,done
print("true trust | wrong@6p | flip 6p->11p | adaptive: wrong, pages, 'close call' %, wrong when not close")
for z,cap in ((1.64,10),(1.64,12),(1.96,12)):
    print(f"-- z={z} cap={cap} pages")
    for T in (95,90,87,84,82,79,74,68,60,50):
        m,se=sim(T/100); true=lvl(np.array(T)); six=lvl(m[:,53]); el=lvl(m[:,98])
        at,done=rule(m,se,z,3,cap); t=m[np.arange(H),at*9-1]; L=lvl(t)
        w=(L!=true); print(f"{T:3d} | {100*(six!=true).mean():4.0f}% | {100*(six!=el).mean():4.0f}% | {100*w.mean():4.0f}% {at.mean():5.1f}p {100*(~done).mean():4.0f}% {100*(w&done).mean():4.1f}%")
