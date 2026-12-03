"""Sum the per-type Iwahori fits (iw_fit.pkl from analyse_iw.py) with multiplicities.
K3 (the only type failing the fit in the triv block) is entered as triv = 10 (5 Tate + 5 non-Tate), see report.
     """
import pickle
res=pickle.load(open('iw_fit.pkl','rb'))
def parse(s): return {} if s=="0" else {int(t.split("p^")[1]):int(t.split("p^")[0]) for t in s.split(" + ")}
tot={'triv':0,'j2':0}; tate={'triv':0,'j2':0}; h1={'triv':0,'j2':0}; j1=0; K3m=None
for T,(m,out,j1s) in res.items():
    for o in out:
        if len(o)==5:
            kind,Ts,Ss,dim,ok=o; assert ok
            tot[kind]+=m*dim; tate[kind]+=m*sum(parse(Ts).values()); h1[kind]+=m*sum(parse(Ss).values())
        else: K3m=m
    v=max(abs(x) for x in j1s[3]); d=0
    while v: d+=v%13; v//=13
    j1+=m*d
tot['triv']+=K3m*10; tate['triv']+=K3m*5
print("triv:",tot['triv'],"Tate",tate['triv'],"H1(C) copies",h1['triv'],"K3 non-Tate",5*K3m)
print("j2 :",tot['j2'],"Tate",tate['j2'],"H1(C) copies",h1['j2'])
print("j1 per character:",j1," total:",tot['triv']+6*j1+tot['j2'])
