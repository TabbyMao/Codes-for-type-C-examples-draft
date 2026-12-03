"""Per-type extraction of Tate polynomials and H^1(C)-multiplicities for the 29 Iwahori types (n=4).
Model (tested, not assumed): with eps = chi(prod a_i), a = a_p(C) of C = Q2 cap Q1^*,
   triv = T_tr(p) - eps*a*S_tr(p), j2 = eps*T_j2(p) - a*S_j2(p), j1 = +-T_j1(p)
T, S polynomials with non-negative integer coefficients, the same at p=11 and p=13."""
import pickle, itertools
from lattice_fast import isotypic_traces
def blocks(cnts,S,n):
    iso=isotypic_traces(cnts,S,n); g={'triv':0,'j1':[],'j2':0}
    for ch,v in iso.items():
        k=sum(ch)
        if k==0: g['triv']=v
        elif k==2: g['j1'].append(v)
        else: g['j2']=v
    return g
pts={}
for tag in ['n4p11split','n4p11sq','n4p13ns','n4p13sq']:
    n,p,c,b,vert,iw,S=pickle.load(open(f'data_{tag}.pkl','rb'))
    Nc=[N for r,P,N in [(r,P,cn[0]) for r,P,cn in vert] if P==(-2,0,0,2)][0]
    a=p+1-Nc
    e=1 if pow(c[0]*c[1]*c[2]*c[3]%p,(p-1)//2,p)==1 else -1
    pts[tag]=dict(p=p,eps=e,a=a,iw={T:(m,blocks(cn,S,n)) for m,T,cn in iw},
                  vert={P:(r,blocks(cn,S,n)) for r,P,cn in vert})
    print(tag,"p=%d eps=%+d a_p(C)=%+d"%(p,e,a))
types=list(pts['n4p11split']['iw'].keys())
def digits(x,p):
    if x<0: return None
    d=[]
    while x: d.append(x%p); x//=p
    return d
def poly(d): return " + ".join(f"{c}p^{i}" for i,c in enumerate(d) if c) or "0"
def solve_pair(v13a, v13b, e3,a3,e4,a4, kind):
    """kind 'triv': v = T - eps a S ; kind 'j2': v = eps T - a S. Returns (T13,S13) from the two p=13 points."""
    # unknowns T,S at p=13: v13a = c1 T + d1 S, v13b = c2 T + d2 S
    if kind=='triv': c1,d1,c2,d2 = 1,-e3*a3,1,-e4*a4
    else: c1,d1,c2,d2 = e3,-a3,e4,-a4
    det=c1*d2-c2*d1
    T=(v13a*d2-v13b*d1); S=(c1*v13b-c2*v13a)
    if T%det or S%det: return None
    return T//det, S//det
P11=pts['n4p11split']; P13a=pts['n4p13ns']; P13b=pts['n4p13sq']
assert P11['eps']*P11['a']==pts['n4p11sq']['eps']*pts['n4p11sq']['a']
res={}
print()
for i,T in enumerate(types):
    m=P11['iw'][T][0]; out=[]
    for kind in ('triv','j2'):
        v11=P11['iw'][T][1][kind]; v11b=pts['n4p11sq']['iw'][T][1][kind]
        va=P13a['iw'][T][1][kind]; vb=P13b['iw'][T][1][kind]
        sol=solve_pair(va,vb,P13a['eps'],P13a['a'],P13b['eps'],P13b['a'],kind)
        if sol is None: out.append((kind,"no integral solution",v11,va,vb)); continue
        T13,S13=sol
        dT,dS=digits(T13,13),digits(S13,13)
        if dT is None or dS is None: out.append((kind,"negative",T13,S13)); continue
        # predicted p=11 value from the same digit polynomials
        Tp=sum(c*11**k for k,c in enumerate(dT)); Sp=sum(c*11**k for k,c in enumerate(dS))
        if kind=='triv': pred=Tp-P11['eps']*P11['a']*Sp; pred_b=Tp-pts['n4p11sq']['eps']*pts['n4p11sq']['a']*Sp
        else: pred=P11['eps']*Tp-P11['a']*Sp; pred_b=pts['n4p11sq']['eps']*Tp-pts['n4p11sq']['a']*Sp
        ok=(pred==v11 and pred_b==v11b)
        dim=sum(dT)+2*sum(dS)
        out.append((kind,poly(dT),poly(dS),dim,ok))
    # j1
    j1s=[sorted(set(pts[t]['iw'][T][1]['j1'])) for t in pts]
    res[T]=(m,out,j1s)
    print(f"{i+1:2d} m={m:2d} Z2={T[0]} Z1={T[1]}")
    for o in out:
        if len(o)==5 and isinstance(o[3],int):
            print(f" {o[0]:4s}: Tate {o[1]:28s} H1(C)-mult {o[2]:16s} dim {o[3]:3d} p=11 check {'OK' if o[4] else 'FAIL'}")

        else: print(" ",o)
    print(" j1 values per point:",j1s)
pickle.dump(res,open('iw_fit.pkl','wb'))
