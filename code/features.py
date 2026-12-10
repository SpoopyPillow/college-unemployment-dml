from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import CAT_COVS, NUM_COVS


def base_encoder(num_cols=NUM_COVS, cat_cols=CAT_COVS, drop=None, min_frequency=10):
    transformers = []

    if num_cols:
        num_pipe = SimpleImputer(strategy="median", add_indicator=True)
        transformers.append(("num", num_pipe, list(num_cols)))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                (
                    "ohe",
                    OneHotEncoder(
                        drop=drop,
                        min_frequency=min_frequency,
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, list(cat_cols)))

    return ColumnTransformer(transformers, verbose_feature_names_out=False)
