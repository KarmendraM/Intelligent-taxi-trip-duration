import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.components.taxi_feature_engineering import TaxiFeatureEngineer
from src.constants import ARTIFACTS_DIR, TARGET_COLUMN
from src.exception import CustomException
from src.logger import logger


class DataTransformation:
    """Fit reusable feature/preprocessing pipeline on train data only (Unit 4)."""

    def __init__(self, artifacts_dir=None):
        self.artifacts_dir = Path(artifacts_dir or ARTIFACTS_DIR)
        self.preprocessor_path = self.artifacts_dir / "preprocessor.pkl"

    def get_data_transformer(self):
        try:
            numeric_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            categorical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            column_transformer = ColumnTransformer(
                transformers=[
                    ("num", numeric_pipeline, TaxiFeatureEngineer.NUMERIC_FEATURES),
                    ("cat", categorical_pipeline, TaxiFeatureEngineer.CATEGORICAL_FEATURES),
                ],
                remainder="drop",
                verbose_feature_names_out=False,
            )
            return Pipeline(steps=[
                ("feature_engineering", TaxiFeatureEngineer()),
                ("column_transformer", column_transformer),
            ])
        except Exception as error:
            logger.exception("Could not construct preprocessing pipeline")
            raise CustomException(error, sys) from error

    def initiate_data_transformation(self, train_path, test_path):
        try:
            logger.info("Starting data transformation")
            train_df = pd.read_csv(train_path, low_memory=False)
            test_df = pd.read_csv(test_path, low_memory=False)

            X_train = train_df.drop(columns=[TARGET_COLUMN])
            y_train = train_df[TARGET_COLUMN].astype(float)
            X_test = test_df.drop(columns=[TARGET_COLUMN])
            y_test = test_df[TARGET_COLUMN].astype(float)

            preprocessor = self.get_data_transformer()
            # Fit only on training data. Test data receives transform only.
            X_train_transformed = preprocessor.fit_transform(X_train, y_train)
            X_test_transformed = preprocessor.transform(X_test)

            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(preprocessor, self.preprocessor_path)

            logger.info("Saved preprocessor to %s", self.preprocessor_path)
            logger.info(
                "Transformed arrays: X_train=%s, X_test=%s",
                X_train_transformed.shape, X_test_transformed.shape,
            )
            return X_train_transformed, y_train, X_test_transformed, y_test
        except Exception as error:
            logger.exception("Data transformation failed")
            raise CustomException(error, sys) from error
