"""Worked example in the saturation walkthrough, target label (6,3), degree one."""
import sys
sys.argv = ['saturation.py','300','1']
exec(open('saturation.py').read().split('for m in range(1, mmax + 1):')[0])
w=(6,3)
ms=monos_of_weight(w[0]-15,w[1])
M=ev_monos(ms)
for name,ring in [('coordinate',R),('ideal',F)]:
    blocks=[]
    for v,B in V1b.items():
        target=ring[2].get((w[0]+v[0],w[1]+v[1]))
        for mult in B:
            X=M*mult%P
            if target is not None:
                E,piv=rref(target)
                X=(X-X[:,piv]@E%P)%P
            blocks.append(X)
    T=np.hstack(blocks)
    r=len(rref(T.T)[0])
    print(name,'label',w,'monomials',ms,'residue rank',r,'kernel dim',len(ms)-r,'span dim',len(ring[1].get(w,[])))
