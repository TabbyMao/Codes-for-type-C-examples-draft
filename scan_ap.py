"""Scan Cartan points a at p=13,17: discriminant character eps = chi(prod a_i) and a_p(C), C = Q2 cap Q1^*."""
import itertools
def leg(x,p):
    x%=p; return 0 if x==0 else (1 if pow(x,(p-1)//2,p)==1 else -1)
def pts_P3(p):
    for v in itertools.product(range(p),repeat=4):
        if any(v) and next(x for x in v if x)==1: yield v
for p in (13,17):
    P3=list(pts_P3(p)); seen={}
    for a in itertools.combinations(range(1,p),4):
        if len({x*x%p for x in a})<4 or any((x+y)%p==0 for x,y in itertools.combinations(a,2)): continue
        inv=[pow(x,p-2,p) for x in a]
        N=sum(1 for v in P3 if sum(a[i]*v[i]*v[i] for i in range(4))%p==0 and sum(inv[i]*v[i]*v[i] for i in
             range(4))%p==0)
        seen.setdefault((leg(a[0]*a[1]*a[2]*a[3],p),p+1-N),a)
    print(p,dict(sorted(seen.items())))
