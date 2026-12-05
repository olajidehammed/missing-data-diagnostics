"""Run repeated synthetic experiments and generate a static report."""
import argparse,csv,json,html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from missingness import simulate, compare, MECHANISMS, TRUE_BETA


def run(out, reps=100, n=400, m=30, seed=20261205):
    if reps<2 or m<2: raise ValueError('Require reps and m >=2')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    records=[]; diagnostics=[]; sensitivity=[]
    children=np.random.SeedSequence(seed).spawn(len(MECHANISMS)*reps)
    for k,mechanism in enumerate(MECHANISMS):
        for r in range(reps):
            dseed,iseed=children[k*reps+r].spawn(2)
            xt,x,y,z=simulate(n,mechanism,np.random.default_rng(dseed))
            fits,rmse,trace=compare(xt,x,y,z,m,np.random.default_rng(iseed))
            for method,e in fits.items():
                records.append(dict(mechanism=mechanism,replicate=r+1,method=method,estimate=e.q,se=e.se,covered=int(e.low<=TRUE_BETA<=e.high),missing_rate=float(np.isnan(x).mean()),mi_mcse=e.mcse))
            if r==0:
                miss=np.isnan(x)
                diagnostics.append(dict(mechanism=mechanism,missing_rate=float(miss.mean()),observed_y_mean=float(y[~miss].mean()),missing_y_mean=float(y[miss].mean()),imputed_mean_rmse=rmse,draw_estimates=trace))
                # Same random draws across deltas, to isolate the shift assumption.
                for delta in [-1.,-.5,0.,.5,1.]:
                    a,_,_=compare(xt,x,y,z,m,np.random.default_rng(iseed),delta)
                    e=a['Multiple imputation'];sensitivity.append(dict(mechanism=mechanism,delta=delta,estimate=e.q,low=e.low,high=e.high))
    summary=[]
    for mechanism in MECHANISMS:
        for method in dict.fromkeys(r['method'] for r in records):
            rr=[r for r in records if r['mechanism']==mechanism and r['method']==method]
            q=np.array([r['estimate'] for r in rr]); coverage=float(np.mean([r['covered'] for r in rr]))
            summary.append(dict(mechanism=mechanism,method=method,mean_estimate=float(q.mean()),bias=float(q.mean()-TRUE_BETA),rmse=float(np.sqrt(np.mean((q-TRUE_BETA)**2))),coverage=coverage,coverage_mcse=float(np.sqrt(coverage*(1-coverage)/reps)),mean_missing_rate=float(np.mean([r['missing_rate'] for r in rr])),mean_mi_mcse=float(np.mean([r['mi_mcse'] for r in rr]))))
    for filename,rows in [('summary.csv',summary),('replicates.csv',records),('sensitivity.csv',sensitivity)]:
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'diagnostics.json').write_text(json.dumps(dict(seed=seed,n=n,reps=reps,m=m,true_beta=TRUE_BETA,examples=diagnostics),indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(11,4),sharey=True,layout='constrained')
    for ax,mechanism in zip(axes,MECHANISMS):
        rr=[r for r in summary if r['mechanism']==mechanism]
        ax.bar(range(4),[r['bias'] for r in rr],color=['#8493a3','#c58745','#ba6573','#227b76']);ax.axhline(0,color='black',lw=.8);ax.set_title(mechanism);ax.set_xticks(range(4),['Oracle','Complete\ncase','Mean\nfill','MI'],fontsize=8)
    axes[0].set_ylabel('Mean estimate − true coefficient');fig.suptitle('Bias across repeated synthetic experiments');fig.savefig(out/'bias.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained',sharey=True)
    for ax,d in zip(axes,diagnostics):
        q=np.array(d['draw_estimates']);ax.plot(np.arange(1,len(q)+1),q,alpha=.65,label='Independent draw');ax.plot(np.arange(1,len(q)+1),np.cumsum(q)/np.arange(1,len(q)+1),label='Running mean');ax.axhline(TRUE_BETA,color='gray',ls=':');ax.set_title(d['mechanism']);ax.set_xlabel('Imputation number')
    axes[0].set_ylabel('Coefficient estimate');axes[-1].legend(fontsize=8);fig.savefig(out/'draws.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    xidx=np.arange(3);ax.bar(xidx,[d['missing_rate']*100 for d in diagnostics],color='#227b76');ax.set_xticks(xidx,MECHANISMS);ax.set_ylabel('Missing x (%)');ax.set_ylim(0,100);ax.set_title('Missingness in first simulated replicate');fig.savefig(out/'missingness.png',dpi=150);plt.close(fig)
    cells=''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]) if isinstance(r[k],str) else f'{r[k]:.3f}')+'</td>' for k in ['mechanism','method','mean_estimate','bias','rmse','coverage','coverage_mcse'])+'</tr>' for r in summary)
    ss=''.join(f"<tr><td>{r['mechanism']}</td><td>{r['delta']:+.1f}</td><td>{r['estimate']:.3f}</td><td>{r['low']:.3f} to {r['high']:.3f}</td></tr>" for r in sensitivity)
    dd=''.join(f"<tr><td>{d['mechanism']}</td><td>{d['missing_rate']:.1%}</td><td>{d['observed_y_mean']:.3f}</td><td>{d['missing_y_mean']:.3f}</td><td>{d['imputed_mean_rmse']:.3f}</td></tr>" for d in diagnostics)
    (out/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Missing data methods lab</title><style>body{{font:16px system-ui;color:#203649;background:#f3f6f8;margin:0}}main{{max-width:1100px;margin:auto;padding:32px 18px}}section{{background:white;border:1px solid #dbe3e9;border-radius:12px;padding:22px;margin:20px 0}}h1{{font-size:clamp(26px,5vw,42px);margin:10px 0}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dbe3e9}}.scroll{{overflow:auto}}small{{color:#426375}}a{{color:#176b63}}.metrics{{display:flex;gap:18px;flex-wrap:wrap}}.metrics b{{display:block;font-size:26px}} </style><main><small>STATISTICAL METHODS · REPRODUCIBLE SIMULATION</small><h1>Missing data diagnostics lab</h1><p>Compare regression estimates under three simulated missingness mechanisms. All data are fictional.</p><section class="metrics"><div><b>{reps}</b> replicates per mechanism</div><div><b>{n}</b> observations per replicate</div><div><b>{m}</b> imputations per replicate</div><div><b>{TRUE_BETA}</b> true coefficient</div></section><section><h2>Bias and interval coverage</h2><img src="bias.png" alt="Mean coefficient bias by method and mechanism"><div class="scroll"><table><thead><tr><th>Mechanism</th><th>Method</th><th>Mean estimate</th><th>Bias</th><th>RMSE</th><th>Coverage (0–1)</th><th>Coverage MCSE</th></tr></thead><tbody>{cells}</tbody></table></div><p>Oracle uses unavailable complete truth. Mean fill intervals are naive; coverage measures frequency across repetitions. Finite simulation uncertainty remains.</p></section><section><h2>Missingness diagnostics</h2><img src="missingness.png" alt="Missing percentages"><div class="scroll"><table><tr><th>Mechanism</th><th>Missing x</th><th>Mean y, x observed</th><th>Mean y, x missing</th><th>Imputed mean RMSE</th></tr>{dd}</table></div><p>First replicate only. True missing values are known only in simulation. Observed patterns cannot establish MAR or MNAR.</p></section><section><h2>Imputation stability</h2><img src="draws.png" alt="Independent imputation coefficient draws and running average"><p>Independent posterior predictive draws, not MCMC chains. No R-hat or burn-in applies. Rubin pooling accounts for within- and between-imputation variance; Monte Carlo SE estimates finite-imputation variability.</p></section><section><h2>MNAR sensitivity: delta shifts</h2><div class="scroll"><table><tr><th>Mechanism</th><th>Shift in missing x</th><th>Estimate</th><th>95% interval</th></tr>{ss}</table></div><p>First replicate per mechanism. Shifts are hypothetical, not estimates of the missingness mechanism.</p></section><section><h2>Download outputs</h2><p><a href="summary.csv">Simulation summary</a> · <a href="replicates.csv">Replicate results</a> · <a href="diagnostics.json">Diagnostics</a> · <a href="sensitivity.csv">Sensitivity analysis</a></p><p>Scope: one partially missing continuous predictor, Gaussian linear models, classical Rubin degrees of freedom. Not a general imputation package or clinical tool.</p></section></main></html>''',encoding='utf-8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='reports');p.add_argument('--reps',type=int,default=100);p.add_argument('--n',type=int,default=400);p.add_argument('--m',type=int,default=30);p.add_argument('--seed',type=int,default=20261205);a=p.parse_args();run(a.out,a.reps,a.n,a.m,a.seed)
