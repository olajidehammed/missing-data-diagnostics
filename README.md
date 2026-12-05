# Missing Data Diagnostics Lab

A reproducible statistical simulation comparing complete-case analysis, naive mean substitution and Bayesian multiple imputation for a partially missing continuous predictor. All records are generated in memory; no real participants or manuscript data are used.

## Run locally

Python 3.11–3.13 recommended.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_lab.py --out reports
```

Open `reports/index.html` or the bundled `docs/index.html` in a browser. Enable GitHub Pages from `main` → `/docs` to publish the demonstration. The default seed is 20261205; the report uses 100 replicates per mechanism, 400 records per replicate and 30 imputations. Change settings with `--reps`, `--n`, `--m`, `--seed`. Very small samples or near-complete missingness can make a regression unidentifiable; the run fails rather than silently substituting an estimator.

## Data-generating model and estimand

Generate independent standard-normal errors, z ~ N(0,1), x = 0.6z + error, y = 2 + 1.5x + 0.7z + error. The target is the coefficient of x in OLS regression of y on x and z; its true value is 1.5. Only x is masked. Missing indicators are independently drawn conditional on the generated data with logistic probabilities calibrated to an expected 30% missingness in each dataset (realised rates vary).

- MCAR: constant missingness probability.
- MAR: probability depends on observed y and z.
- MNAR: probability depends on the potentially unobserved x itself.

These labels are known by construction, not inferred from observed data. The simulated outcome-dependent MAR mechanism can bias complete-case regression; the example does not imply every MAR complete-case analysis is biased.

## Methods

1. Full-data oracle: fit OLS before masking, available only in simulation.
2. Complete case: fit OLS among rows with observed x.
3. Mean fill: replace missing x with the observed mean, then fit OLS; ordinary standard errors are naive because imputation uncertainty is ignored.
4. Multiple imputation: fit Gaussian x ~ y + z among observed x. With the usual improper prior p(beta, sigma^2) proportional to 1/sigma^2, sample residual variance from the scaled inverse-chi-square posterior, coefficients from their conditional multivariate normal posterior, then missing x from the corresponding predictive distribution. Observed x is unchanged. Fit the substantive OLS model to each completed dataset.

For scalar estimates Q_j and complete-data variances U_j, Rubin pooling uses Qbar = mean(Q_j), W = mean(U_j), B = sample variance(Q_j), T = W + (1+1/m)B. The pooled SE is sqrt(T); classical MI degrees of freedom are (m−1)[T/((1+1/m)B)]², with a normal limit when B=0. This is the large-sample Rubin df convention, not the small-sample Barnard–Rubin adjustment. The Monte Carlo SE of the pooled point estimate is sqrt(B/m). Ordinary OLS intervals use residual t degrees of freedom.

## Diagnostics and outputs

- `summary.csv`: bias, RMSE, empirical 95% coverage, binomial plug-in coverage Monte Carlo SE, missing rate, mean finite-imputation MCSE.
- `replicates.csv`: method-specific estimates and coverage indicators for 300 simulated datasets (1,200 rows).
- `diagnostics.json`: first replicate per mechanism, observed vs missing-group outcome means, missingness rate, imputed-mean RMSE against known simulated truth and independent draw sequence.
- `sensitivity.csv`: shift missing x by delta from −1 to +1 in the first replicate of each mechanism, using common random numbers. These are hypothetical pattern-mixture shifts, not identified corrections for MNAR.
- `bias.png`, `missingness.png`, `draws.png`: simulation bias, missingness percentages and running means of independent posterior draws.

Imputation draws are independent conditional on the observed data; there is no Markov chain, so burn-in and R-hat are not applicable. The running average is a finite-draw stability illustration, not a convergence proof. Coverage Monte Carlo SE is a plug-in approximation and can be zero at boundary proportions; 100 replicates give limited precision. MCSE for imputation and MCSE for simulation coverage are different quantities.

## Testing and scope

Fourteen unit tests cover mechanism generation, reproducibility, OLS, rank deficiency, hand-calculated Rubin pooling, invalid inputs, preserved observations, posterior variability and delta shifts. GitHub Actions is configured to run tests and a small end-to-end simulation on Python 3.11–3.13. Local tests passed; remote results are not established until CI runs.

This is a focused portfolio prototype, not a general MICE library. No categorical or multivariate incomplete variables, survey weights, nonlinear models, cluster designs, causal inference or automatic identification of missingness mechanisms. Standard MAR imputation may be biased under MNAR; sensitivity scenarios are illustrative. No clinical use. AI coding assistance was used; review the code and methodology before applying to real studies. See LICENSE if added by the repository owner.

## References

- *Multiple Imputation for Incomplete Data in Epidemiologic Studies*. https://pmc.ncbi.nlm.nih.gov/articles/PMC5860387/
- *Missing Data in Clinical Research: A Tutorial on Multiple Imputation*. https://pmc.ncbi.nlm.nih.gov/articles/PMC8499698/
- *Missing data: A statistical framework for practice*. https://doi.org/10.1002/bimj.202000196
