from pathlib import Path

SEED = 123

DATA_DIR = Path("../data")
FIGURES_DIR = Path("../report/figures")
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
EXTRA_OUTCOMES = ["prop_Employed", "prop_Out of labor force"]
KEEP_COLS = ["ID", OUTCOME, TREATMENT] + COVARIATES + EXTRA_OUTCOMES
