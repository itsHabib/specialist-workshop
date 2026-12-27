"""Equal-group loss comparison. Units are nonnegative integral micro-losses.
Rows: [group, candidate, baseline0, ...]. Mean rows inside each group,
then mean groups. Choose a SINGLE strongest overall baseline (smallest
mean; first column wins ties). Require strict improvement AND strict
majority of groups won. Report exact reduced advantage baseline minus
candidate. Reject malformed structure as {"invalid":True}.
"""
from fractions import Fraction
ENTRY="compare"
SEED=271031
CASES=160
MIN_WITNESSES=8
FIXTURE_FORBIDDEN_LITERALS=("paired-imbalance","271031")
EXAMPLES={"paired-imbalance": (([[0,0,10,0],[0,2,10,0],[1,5,0,10]],),
 {"baseline":0,"gain":[2,1],"groups":2,"wins":1,"advance":False})}

def requires(x):
    return isinstance(x,(tuple,list)) and len(x)==1

def ensures(x,y):
    rows=x[0]
    if not (type(rows)==list and rows and all(type(r)==list and len(r)>=3 and len(r)==len(rows[0])
            and all(type(v)==int and v>=0 for v in r) for r in rows)):
        return y=={"invalid":True} and y.get("invalid") is True
    groups=set(r[0] for r in rows)
    def avg(g,j):
        values=[r[j] for r in rows if r[0]==g]
        return Fraction(sum(values),len(values))
    def gain(j):
        return sum(avg(g,j)-avg(g,1) for g in groups)/len(groups)
    j=min(range(2,len(rows[0])),key=gain)
    d=gain(j)
    n=sum(avg(g,j)>avg(g,1) for g in groups)
    return type(y)==dict and type(y.get('advance'))==bool and all(type(y.get(k))==int for k in ['wins','groups','baseline']) and type(y.get('gain'))==list and all(type(z)==int for z in y['gain']) and y==dict(baseline=j-2,gain=[d.numerator,d.denominator],wins=n,groups=len(groups),advance=n*2>len(groups) and d>0)

def generate_case(rng,i):
    if i%8==0:
        return ([[],None,[[0,1]],[[0,2,3],[1,1,3,4]],[[1,2,False]],[[1,-1,2]],[[0,1,1.5]]][rng.below(7)],)
    n=1+rng.below(4)
    return ([[rng.below(5)]+[rng.below(10) for j in range(n+1)] for _ in range(1+rng.below(12))],)

def planted(rows,mode):
    if not (type(rows)==list and rows and all(type(r)==list and len(r)>=3 and len(r)==len(rows[0])
            and all(type(v)==int and v>=0 for v in r) for r in rows)):
        return {"invalid":True}
    groups={r[0] for r in rows}
    choices=[]
    for j in range(2,len(rows[0])):
        gains=[]
        for g in groups:
            a=[r[j]-r[1] for r in rows if g==r[0]]
            gains.append(Fraction(sum(a),len(a)))
        d=sum(gains)/len(gains)
        if mode=='sample':
            d=Fraction(sum(r[j]-r[1] for r in rows),len(rows))
        choices.append((d,j,sum(z>0 for z in gains)))
    d,j,w=min(choices,key=lambda t:(t[0],-t[1] if mode=='tie' else t[1]))
    return dict(baseline=j-2,gain=[d.numerator,d.denominator],groups=len(groups),wins=w,
                advance=d>0 and (mode=='mean' or 2*w>len(groups)))
MUTANTS={k:lambda rows,m=k:planted(rows,m) for k in ('sample','tie','mean')}

