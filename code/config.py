from pathlib import Path

SEED = 123
N_FOLDS = 5
FOLD_COL = "fold"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TABPFN_RESULTS_DIR = RESULTS_DIR / "tabpfn"
FIGURES_DIR = ROOT / "report" / "figures"
CAUSAL_RESULTS_DIR = RESULTS_DIR / "causal"
EDA_RESULTS_DIR = RESULTS_DIR / "eda"
RAW_DATA_PATH = DATA_DIR / "stat486_nlsy97_employment.csv"
CLEAN_DATA_PATH = DATA_DIR / "nlsy97_clean.pkl"

OUTCOME = "prop_Unemployed"
TREATMENT = "compcoll_age25"
NUM_COVS = [
    "age97",
    "father_educ_years",
    "mother_educ_years",
    "parinc",
    "intact",
    "sibsz",
    "asvab_mv_pct",
    "grades8th",
    "hsprog",
    "gpa",
    "delinq",
    "tchgood",
    "schsafe",
    "res_children_age17",
]
CAT_COVS = [
    "sex",
    "race",
    "region_age17",
    "urban_rural_age17",
    "peers_aspiration_college",
    "marstat_age17",
]
COVARIATES = NUM_COVS + CAT_COVS

EXTRA_PROP_OUTCOMES = [
    "prop_Employed",
    "prop_Out of labor force",
    "prop_Not working (unclear if unemployed or NILF)",
    "prop_Active military",
]
EXTRA_WEEKS_OUTCOMES = [
    "weeks_Unemployed",
    "weeks_Employed",
    "weeks_Out of labor force",
    "weeks_Not working (unclear if unemployed or NILF)",
    "weeks_Active military",
]
EXTRA_OUTCOMES = EXTRA_PROP_OUTCOMES + EXTRA_WEEKS_OUTCOMES
KEEP_COLS = ["ID", OUTCOME, TREATMENT] + COVARIATES + EXTRA_OUTCOMES

CLIP = 0.01
