import numpy as np, time, json
from scipy.stats import norm
from simcore import simex_orderm, orderm_emp, WEIGHTS, LAMS
out={}
# ---- (1) D3: exact theta_m(g) for groups, m=3 ----
med,sdl=100,0.6
q=norm.ppf([1/3,2/3]); cuts=np.log(med)+sdl*np.array([-0.4307,0.4307])
z=np.linspace(-6,6,24001); dz=z[1]-z[0]; logE=np.log(med)+sdl*z; wz=norm.pdf(z)*dz
groups=[logE<cuts[0],(logE>=cuts[0])&(logE<cuts[1]),logE>=cuts[1]]
t=np.linspace(-1.5,1.5,6001); dt=t[1]-t[0]
FU=lambda x: np.clip(x/0.7,0,1)
d3={}
for beta in (0.0,-0.05,-0.10,0.05):
    th=[]
    for g in groups:
        ell=beta*(logE[g]-np.log(med)); w=wz[g]/wz[g].sum()
        F=(w[None,:]*FU(t[:,None]-ell[None,:])).sum(1)
        S=(1-F)**3; th.append(t[0]+(S.sum()-0.5*(S[0]+S[-1]))*dt)
    d3[str(beta)]={'theta':th,'small_minus_large':th[0]-th[2],'approx':-1.309*beta}
out['d3_exact']=d3; print('D3 exact',{k:round(v['small_minus_large'],4) for k,v in d3.items()})
# ---- (2) analytic vs simulated SIMEX, n=2000, median 100, m=3 ----
rng=np.random.default_rng(7); n=2000
U=rng.uniform(0,0.7,n); E=np.exp(rng.normal(np.log(100),0.6,n)); O=rng.poisson(E*np.exp(U))
y=np.log((O+0.5)/E); s2=1/(O+0.5)
t0=time.time(); r=simex_orderm(y,s2,(3,)); ta=time.time()-t0
res={'analytic':{'aug4':r[3]['aug4'],'se_aug4':r[3]['se_aug4'],'time':ta}}
for B in (40,200):
    ests=[];t0=time.time()
    for rep in range(30):
        vals=[orderm_emp(y,3)]
        for l in LAMS[1:]:
            vals.append(np.mean([orderm_emp(y+np.sqrt(l*s2)*rng.standard_normal(n),3) for _ in range(B)]))
        ests.append(WEIGHTS['aug4']@np.array(vals))
    tt=(time.time()-t0)/30
    res[f'sim_B{B}']={'mean':float(np.mean(ests)),'mc_sd':float(np.std(ests,ddof=1)),'time':tt}
out['simex_compare']=res; print(res)
# ---- (3) order-alpha vs order-m under noise (population, Unif(0,0.7)) ----
w=0.7; tt_=np.linspace(-1.5,2.2,40001); dtt=tt_[1]-tt_[0]
def Fs(s):
    if s==0: return np.clip(tt_/w,0,1)
    return (tt_*norm.cdf(tt_/s)+s*norm.pdf(tt_/s)-(tt_-w)*norm.cdf((tt_-w)/s)-s*norm.pdf((tt_-w)/s))/w
oa={}
for s in (0.0,0.05,0.1,0.2):
    F=Fs(s); S3=(1-F)**3
    th3=tt_[0]+(S3.sum()-0.5*(S3[0]+S3[-1]))*dtt
    q25=float(np.interp(0.25,F,tt_)); q10=float(np.interp(0.10,F,tt_))
    oa[str(s)]={'order3':th3,'q25':q25,'q10':q10}
out['order_alpha']=oa; print('order-alpha', {k:{kk:round(vv,4) for kk,vv in v.items()} for k,v in oa.items()})
json.dump(out,open('extras.json','w'),indent=1)
