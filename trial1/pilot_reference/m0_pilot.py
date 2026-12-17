"""Minimal delayed-reconstruction rate RNN. Reference implementation in JAX.
No class labels or representational targets enter training. CPU only.
Run: python m0_pilot.py --out results
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse, json, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--epochs', type=int, default=25)
    args = p.parse_args()
    start = time.perf_counter()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    d, n, k, batch = 32, 64, 4, 64
    dt, tau, enc, delay, read = 20., 100., 40, 40, 5
    T = enc + delay
    # Class prototypes and residuals occupy the same coordinates. Equal expected energy.
    mu = rng.normal(size=(k,d)); mu -= mu.mean(axis=0)
    mu /= np.sqrt(np.mean(mu**2)); mu = mu.astype(np.float32)
    def make_split(per_class):
        c = np.repeat(np.arange(k), per_class)
        residual = rng.normal(size=(len(c),d)).astype(np.float32)
        x = mu[c] + residual
        order = rng.permutation(len(c))
        return x[order], c[order], residual[order]
    train, val, test = [make_split(m) for m in (128, 32, 64)]
    alpha = dt / tau
    key = jax.random.PRNGKey(args.seed)
    a,b,c = jax.random.split(key,3)
    params = dict(U=jax.random.normal(a,(d,n))/np.sqrt(d),
                  W=jax.random.normal(b,(n,n))*0.8/np.sqrt(n),
                  V=jax.random.normal(c,(n,d))/np.sqrt(n),
                  b=jnp.zeros(n), o=jnp.zeros(d))
    initial_params = params
    @jax.jit
    def states(p, x):
        # Constant stimulus for encoding, then zero input. No phase or category cue.
        def step(h, t):
            u = jnp.where(t < enc, x, 0.)
            h = (1-alpha)*h + alpha*jnp.tanh(h@p['W'] + u@p['U'] + p['b'])
            return h, h
        _, hs = jax.lax.scan(step, jnp.zeros((x.shape[0],n)), jnp.arange(T))
        return hs
    @jax.jit
    def predict(p,x):
        hs=states(p,x)
        return hs[-read:]@p['V']+p['o']
    def loss(p,x):
        return jnp.mean((predict(p,x)-x[None,:,:])**2)
    eval_loss=jax.jit(loss)
    init,update,get=optimizers.adam(0.003)
    opt=init(params)
    @jax.jit
    def train_step(step,opt,x):
        l,g=jax.value_and_grad(loss)(get(opt),x)
        return update(step,g,opt),l
    history=[]; best=float('inf'); best_params=None; it=0; best_epoch=0
    for epoch in range(args.epochs):
        order=rng.permutation(len(train[0]))
        ls=[]
        for i in range(0,len(order),batch):
            opt,l=train_step(it,opt,jnp.asarray(train[0][order[i:i+batch]])); it+=1
            ls.append(float(l))
        current=get(opt); vl=float(eval_loss(current,jnp.asarray(val[0])))
        history.append((epoch+1,float(np.mean(ls)),vl))
        if vl<best:
            best=vl; best_params=current; best_epoch=epoch+1
        if epoch==0 or (epoch+1)%5==0:
            print(f'epoch {epoch+1:02d}: train={history[-1][1]:.5f}, val={vl:.5f}',flush=True)
    p=best_params
    trh=np.asarray(states(p,jnp.asarray(train[0])))
    teh=np.asarray(states(p,jnp.asarray(test[0])))
    pred=np.asarray(predict(p,jnp.asarray(test[0]))).mean(axis=0)
    xtr,ctr,rtr=train; xte,cte,rte=test
    # Fixed same-class foil chosen independent of prediction (not part of training).
    foil=np.array([rng.choice(np.flatnonzero((cte==ci)&(np.arange(len(cte))!=i))) for i,ci in enumerate(cte)])
    target_dist=((pred-xte)**2).sum(1); foil_dist=((pred-xte[foil])**2).sum(1)
    mse=lambda x,y: float(np.mean((x-y)**2))
    def score(a,b,base):
        return float(1-((a-b)**2).sum()/((a-base)**2).sum())
    def probes(A,B):
        # Category prototype regression; residual regression after conditioning on class.
        scale=StandardScaler().fit(A)
        ac,bc=scale.transform(A),scale.transform(B)
        cp=Ridge(alpha=1.).fit(ac,mu[ctr]).predict(bc)
        # Center hidden activity by training-set class means; class label is analyst-only.
        means=np.stack([A[ctr==i].mean(0) for i in range(k)])
        ra,rb=A-means[ctr],B-means[cte]
        s=StandardScaler().fit(ra)
        rp=Ridge(alpha=1.).fit(s.transform(ra),rtr).predict(s.transform(rb))
        return score(mu[cte],cp,mu[ctr].mean(0)),score(rte,rp,rtr.mean(0))
    sample=np.unique(np.r_[np.arange(3,T,4),enc-1,T-1]); trace=[]
    for t in sample:
        rc,ri=probes(trh[t],teh[t]); trace.append(((t+1)*dt,rc,ri))
    trace=np.asarray(trace); input_probe=probes(xtr,xte)
    windows={'early_encoding':(0,10),'late_encoding':(30,40),'early_delay':(40,50),'late_delay':(70,80)}
    wp={}
    for name,(a,b) in windows.items():
        rc,ri=probes(trh[a:b].mean(0),teh[a:b].mean(0)); wp[name]={'category_R2':rc,'conditional_residual_R2':ri}
    # Diagnostic only: identical architecture before memory training, same analysis.
    untrh=np.asarray(states(initial_params,jnp.asarray(xtr)))
    unteh=np.asarray(states(initial_params,jnp.asarray(xte)))
    untrained_wp={}
    for name,(a,b) in windows.items():
        rc,ri=probes(untrh[a:b].mean(0),unteh[a:b].mean(0)); untrained_wp[name]={'category_R2':rc,'conditional_residual_R2':ri}
    # RDM geometry (Euclidean distance rank correlation); no evidence of information loss by itself.
    a=teh[0:10].mean(0); b=teh[30:40].mean(0)
    geom=float(spearmanr(pdist(a),pdist(b)).statistic)
    report={'seed':args.seed,'jax':jax.__version__,'device':str(jax.devices()[0]),'input_dim':d,'hidden_dim':n,'classes':k,'dt_ms':dt,'tau_ms':tau,'encoding_ms':enc*dt,'delay_ms':delay*dt,'train_val_test_items':[len(train[0]),len(val[0]),len(test[0])],'epochs':args.epochs,'best_validation_epoch':best_epoch,'best_validation_mse':best,'test_final_window_mse':float(eval_loss(p,jnp.asarray(xte))),'test_mean_prediction_mse':mse(pred,xte),'train_mean_baseline_mse':mse(xtr.mean(0),xte),'oracle_category_prototype_mse':mse(mu[cte],xte),'same_category_2AFC':float(np.mean(target_dist<foil_dist)+0.5*np.mean(target_dist==foil_dist)),'input_probe_R2':{'category':input_probe[0],'conditional_residual':input_probe[1]},'window_probes':wp,'untrained_diagnostic_window_probes':untrained_wp,'early_late_encoding_RDM_spearman':geom,'seconds_before_plot':time.perf_counter()-start}
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savetxt(out/'training.csv',history,delimiter=',',header='epoch,train_mse,val_mse',comments='')
    np.savetxt(out/'probes.csv',trace,delimiter=',',header='time_ms,category_R2,conditional_residual_R2',comments='')
    np.savez_compressed(out/'model_and_test.npz',**{f'param_{k}':np.asarray(v) for k,v in p.items()},test_x=xte,test_category=cte,test_residual=rte,test_prediction=pred,mu=mu,test_hidden=teh)
    plt.figure(figsize=(7,4)); hh=np.asarray(history); plt.plot(hh[:,0],hh[:,1],label='Train'); plt.plot(hh[:,0],hh[:,2],label='Validation'); plt.xlabel('Epoch'); plt.ylabel('Reconstruction MSE'); plt.legend(); plt.tight_layout(); plt.savefig(out/'training.png',dpi=150); plt.close()
    plt.figure(figsize=(7,4)); plt.plot(trace[:,0],trace[:,1],label='Category prototype R²'); plt.plot(trace[:,0],trace[:,2],label='Conditional item residual R²'); plt.axvline(enc*dt,ls='--',label='Input offset'); plt.xlabel('Time from input onset (ms)'); plt.ylabel('Held-out probe R²'); plt.legend(); plt.tight_layout(); plt.savefig(out/'representation.png',dpi=150); plt.close()
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    main()
