### Master Task List

**A. Shared Setup & EDA (Must finish first to unblock everyone)**

  

- **A1. Clean data & lock shared splits:** Load `STAT486_NLSY97.csv`, convert NLSY invalid codes (`"Invalid Skip"`, `"Non-interview"`, `"Unknown"`, `""`) to `NA`, drop rows missing `prop_Unemployed` or `compcoll_age25`, keep only the 20 pre-college covariates (drop `ID`, `DOB`, and all post-age-25 `weeks_*` / `prop_*` columns), and save a single fixed 5-fold CV split (stratified on `compcoll_age25`) so every teammate uses identical folds.
    
- **A2. Missingness & outcome summary:** Compute missingness rates for $Y$, $A$, and all 20 covariates, plus summary stats (mean, median, IQR, % zero) for `prop_Unemployed` overall and by $A \in \{0,1\}$.
    
- **A3. Covariate balance & Figure 1:** Compute standardized mean differences (SMDs) across all 20 covariates between $A=1$ and $A=0$, and build **Figure 1** (two-panel EDA: top covariate SMDs Love plot + `prop_Unemployed` distribution by college completion).
    

**B. Goal 1 — Who Completes College ($\hat{\pi}(X) = P(A=1 \mid X)$)**

  

- **B1. Cross-validated classification benchmark:** Fit L1/L2 logistic regression, Random Forest, GBM/XGBoost, **TabPFNClassifier** (on raw unencoded 20-column features via GPU/Colab or `tabpfn-client`), and a stacked ensemble on the shared 5 folds; record held-out log-loss and ROC AUC.
    
- **B2. Predictor direction & importance:** Extract standardized L1/L2 logistic coefficients (for direction/magnitude) and run **LOCO variable importance** (held-out log-loss increase when dropping each covariate or feature group) on the best flexible model.
    
- **B3. Figure 2 (Goal 1 visual):** Plot top predictors of college completion (LOCO importance annotated with direction from logistic regression) or held-out model comparison.
    

**C. Goal 2 — Causal Effect of College Completion on Unemployment (AIPW + TabPFN)**

  

- **C1. Baseline estimators:** Compute Naive difference-in-means, Regression adjustment (G-formula), and cross-fitted IPW using the shared 5 folds.
    
- **C2. Cross-fitted, stacked AIPW (primary estimator):** Adapt the HW6 `crossfit_aipw` pipeline for continuous $Y$ (binomial log-loss stacking for $\hat{\pi}$, squared-error/linear stacking for $\hat{\mu}_0, \hat{\mu}_1$), including **TabPFNClassifier** and **TabPFNRegressor** in the base learner library; compute ATE, SE, and 95% CI.
    
- **C3. `DoubleMLIRM` verification + TabPFN-only check:** Run `DoubleMLIRM(..., score="ATE", n_folds=5, clipping_threshold=0.01)` with (i) a standard sklearn/boosting stack and (ii) standalone `TabPFNClassifier`/`TabPFNRegressor` (as in DoubleML's official TabPFN workflow) to cross-check the manual AIPW estimate.
    
- **C4. Diagnostics & Figure 3:** Check propensity score overlap (density plot of $\hat{\pi}(X)$ by $A$, quantiles, and clipping count) and plot outer-fold CV loss by learner (base learners held-out vs. stack fitted) for $\hat{\pi}, \hat{\mu}_0, \hat{\mu}_1$.
    

**D. Heterogeneity (CATE) & PCS Stability Checks**

  

- **D1. CATE heterogeneity:** Regress the cross-fitted AIPW pseudo-outcomes $\hat{\phi}_i$ on a key baseline modifier (`asvab_mv_pct` or `parinc`) via subgroup AIPW (quartiles) or a cubic regression spline to see who benefits most from college.
    
- **D2. PCS stability perturbations:** Re-run AIPW varying one decision at a time: (i) $K=10$ folds, (ii) alternative imputation (median + indicator vs. zero + indicator), (iii) propensity clipping ($0.01$ vs. $0.025$/$0.05$), and (iv) learner subsets (linear-only vs. trees-only vs. TabPFN-only vs. full stack).
    
- **D3. Substantive outcome check:** Re-run AIPW on `prop_Employed` to verify whether reduced unemployment reflects higher employment rather than labor-force exit (`prop_Out of labor force`).
    
- **D4. Figure 4 & Results Table:** Build the compact 5-row ATE estimator table (Naive, G-formula, IPW, Stacked AIPW, DoubleML/TabPFN) and **Figure 4** (forest plot of PCS stability perturbations + subgroup CATE).
    

**E. Two-Page LaTeX Report (`report_template.pdf`)**

  

- **E1. Draft sections:** Write Introduction, Data & EDA, Statistical Methods, Results, Diagnostics & Limitations (NUC, positivity, interference, NILF/zero-inflation, dataset caveat), and Conclusion + References.
    
- **E2. Format, tighten & verify:** Drop all 4 figures and 1 table into `report_template`, enforce the strict 2-page limit, verify every number against notebook outputs, and do a clean Restart & Run All on the code.
    

### How to Split It Up

#### 4-Person Team (Cleanest Parallel Split)

| **Person**                               | **Owned Tasks**                                  | **Primary Deliverables**                                                                                                                                      |
| ---------------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Member 1 (Data + Goal 1)**             | A1, A2, A3, B1, B2, B3                           | Shared preprocessing & fold script, **Figure 1** (EDA/balance), Goal 1 CV table + LOCO results, **Figure 2**, draft Section 2 & Goal 1 Results.               |
| **Member 2 (Core AIPW + TabPFN)**        | C1, C2, C3, C4                                   | Cross-fitted stacked AIPW (with TabPFN), `DoubleMLIRM` checks, overlap + CV loss diagnostics, **Figure 3**, draft Section 3 & Goal 2 Results.                 |
| **Member 3 (CATE + PCS Stability)**      | D1, D2, D3, D4                                   | Subgroup/spline CATE, all PCS stability runs, `prop_Employed` sensitivity check, **Figure 4** & ATE comparison table, draft Section 5.                        |
| **Member 4 (Report Lead + Integration)** | B1/C3 TabPFN setup (if GPU/Colab needed), E1, E2 | Set up `report_template` LaTeX repo, standardize figure styling/fonts across all 4 plots, write Sections 1 & 6 + References, trim to exact 2 pages, final QA. |
|                                          |                                                  |                                                                                                                                                               |

#### 3-Person Team (If you have 3 people)

- **Member 1:** Data setup & EDA (**A1–A3**) + Goal 1 classification & LOCO (**B1–B3**) + draft Sections 1 & 2.
    
- **Member 2:** Core AIPW + TabPFN + `DoubleMLIRM` + overlap/CV diagnostics (**C1–C4**) + draft Section 3 & Goal 2 Results.
    
- **Member 3:** CATE + PCS stability + `prop_Employed` check (**D1–D4**) + LaTeX assembly/trimming (**E1–E2**) + draft Sections 5 & 6.
    

### 4-Day Sprint Schedule (Finish by Sunday, Dec 13)

| **Day**                  | **Goal**                   | **Concrete Checkpoints**                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Tonight (Wed, Dec 9)** | Unblock tomorrow           | Assign roles, create shared GitHub/Drive/Overleaf folder, and have **Member 1 finish A1** (shared cleaned dataset + 5-fold split CSV) so everyone starts immediately Thursday morning.                                                                                                                                                                                                                                                                                               |
| **Thu, Dec 10**          | EDA + Core Models Running  | **M1:** Finish A2–A3 + B1 (Goal 1 classifiers + TabPFN).<br><br>  <br>  <br><br>**M2:** Finish C1–C2 (Naive/G-formula/IPW + manual stacked AIPW with TabPFN).<br><br>  <br>  <br><br>**M3:** Set up D1–D3 scripts (waiting on M2's out-of-fold $\hat{\phi}_i$ or running `DoubleMLIRM` stability perturbations in parallel).<br><br>  <br>  <br><br>**M4 (if 4):** Set up Overleaf `report_template`, write Section 1 & Limitations skeleton, test `tabpfn`/Colab runtime if needed. |
| **Fri, Dec 11**          | All Numbers & Plots Locked | **M1:** Finish B2–B3 (LOCO + final **Fig 1 & Fig 2**).<br><br>  <br>  <br><br>**M2:** Finish C3–C4 (`DoubleMLIRM` + TabPFN check + final **Fig 3**).<br><br>  <br>  <br><br>**M3:** Finish D1–D4 (CATE + PCS stability + `prop_Employed` + final **Fig 4** & ATE table).<br><br>  <br>  <br><br>**End-of-day sync (15 min):** Freeze all numbers and agree on the 4 final figures.                                                                                                   |
| **Sat, Dec 12**          | Full 2-Page Draft          | Everyone writes their assigned LaTeX paragraphs directly in Overleaf (bullet-tight, no fluff) and drops in Figures 1–4 + Table 1. First full compile to see how much over 2 pages you are.                                                                                                                                                                                                                                                                                           |
| **Sun, Dec 13**          | Cut to 2 Pages & Final QA  | Tighten prose and resize figures to hit **exactly 2 pages** cleanly; check figure readability at print size; cross-check every number in text/tables against code outputs; run Restart & Run All on final notebooks. Done a full week before the Dec 20 deadline (and completely out of the way of your Dec 17 final exam).                                                                                                                                                          |
