"""Synthetic regression missing-data lab; no patient data, no MCMC."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import t, norm

TRUE_BETA = 1.5
MECHANISMS = ('MCAR','MAR','MNAR')


def simulate(n, mechanism, rng, rate=.30):
    """x is the only incomplete variable; y and z are always observed."""
    if n < 20 or not 0 < rate < 1 or mechanism not in MECHANISMS:
        raise ValueError('Require n>=20, 0<rate<1 and a known mechanism')
    z = rng.normal(size=n)
    x = .6*z + rng.normal(size=n)
    y = 2 + TRUE_BETA*x + .7*z + rng.normal(size=n)
    signal = {'MCAR': np.zeros(n), 'MAR': .9*(y-y.mean())/y.std()+.4*z,
              'MNAR': 1.3*x}[mechanism]
    intercept = brentq(lambda a: expit(a+signal).mean()-rate,-100,100)
    mask = rng.random(n) < expit(intercept+signal)
    observed = x.copy(); observed[mask] = np.nan
    return x, observed, y, z


def design(*columns):
    return np.column_stack([np.ones(len(columns[0])), *columns])


def fit_ols(a, y):
    """Return coefficients, residual variance, covariance and residual df."""
    if a.ndim != 2 or y.ndim != 1 or len(a)!=len(y) or not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError('Invalid OLS input')
    df = len(y)-a.shape[1]
    if df <= 0 or np.linalg.matrix_rank(a)<a.shape[1]:
        raise ValueError('Insufficient observations or rank-deficient design')
    b = np.linalg.lstsq(a,y,rcond=None)[0]
    s2 = float(np.sum((y-a@b)**2)/df)
    return b,s2,s2*np.linalg.inv(a.T@a),df


@dataclass(frozen=True)
class Estimate:
    q: float
    se: float
    low: float
    high: float
    df: float
    mcse: float = 0.


def analyze(x,y,z):
    b,_,cov,df=fit_ols(design(x,z),y)
    q=float(b[1]); se=float(np.sqrt(cov[1,1])); half=t.ppf(.975,df)*se
    return Estimate(q,se,q-half,q+half,df)


def imputations(x,y,z,m,rng,delta=0.):
    """Independent posterior predictive draws with p(beta,sigma^2)∝1/sigma^2.

    Delta shifts only missing x values; this is a sensitivity assumption.
    """
    if m<2 or not np.isfinite(delta): raise ValueError('Require m>=2 and finite delta')
    if len(x)!=len(y) or len(x)!=len(z) or np.isinf(x).any(): raise ValueError('Invalid input')
    a=design(y,z); obs=~np.isnan(x)
    b,s2,_,df=fit_ols(a[obs],x[obs]); inv=np.linalg.inv(a[obs].T@a[obs])
    if s2<=0: raise ValueError('Positive residual variance required')
    for _ in range(m):
        s2_draw=df*s2/rng.chisquare(df)
        b_draw=rng.multivariate_normal(b,s2_draw*inv)
        completed=x.copy()
        completed[~obs]=a[~obs]@b_draw+rng.normal(0,np.sqrt(s2_draw),sum(~obs))+delta
        yield completed


def pool(q,u):
    """Scalar Rubin pooling with classical large-sample MI degrees of freedom."""
    q=np.asarray(q,float);u=np.asarray(u,float)
    if q.ndim!=1 or q.shape!=u.shape or len(q)<2 or not np.isfinite(q).all() or not np.isfinite(u).all() or (u<0).any():
        raise ValueError('At least two finite estimates and nonnegative variances required')
    m=len(q); w=float(u.mean()); b=float(q.var(ddof=1)); total=w+(1+1/m)*b
    df=float('inf') if b==0 else (m-1)*(total/((1+1/m)*b))**2
    half=(norm.ppf(.975) if np.isinf(df) else t.ppf(.975,df))*np.sqrt(total)
    mean=float(q.mean())
    return Estimate(mean,float(np.sqrt(total)),mean-half,mean+half,df,float(np.sqrt(b/m)))


def compare(x_true,x,y,z,m,rng,delta=0.):
    obs=~np.isnan(x)
    mean_fill=np.where(obs,x,np.mean(x[obs]))
    draws=list(imputations(x,y,z,m,rng,delta))
    fits=[analyze(d,y,z) for d in draws]
    results={'Full data (oracle)':analyze(x_true,y,z), 'Complete case':analyze(x[obs],y[obs],z[obs]),
             'Mean fill (naive)':analyze(mean_fill,y,z), 'Multiple imputation':pool([f.q for f in fits],[f.se**2 for f in fits])}
    # RMSE of the average of posterior predictive draws, evaluated only on simulated missing truth.
    rmse=float(np.sqrt(np.mean((np.mean(draws,axis=0)[~obs]-x_true[~obs])**2))) if (~obs).any() else None
    return results,rmse,[f.q for f in fits]
