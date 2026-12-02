import json
import sys
import time
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_validate

from src.constants import ARTIFACTS_DIR, CV_FOLDS, RANDOM_STATE
from src.exception import CustomException
from src.logger import logger


class ModelTrainer:
    """Compare regression candidates, tune the strongest and evaluate once on held-out data."""

    def __init__(self, artifacts_dir=None, cv_folds=None):
        self.artifacts_dir = Path(artifacts_dir or ARTIFACTS_DIR)
        self.cv_folds = CV_FOLDS if cv_folds is None else int(cv_folds)
        self.model_path = self.artifacts_dir / "model.pkl"

    @staticmethod
    def _log_target(regressor):
        # Use the same log1p target treatment for all candidate regressors.
        # Predictions are inverse-transformed back into seconds for evaluation.
        return TransformedTargetRegressor(
            regressor=regressor, func=np.log1p, inverse_func=np.expm1,
            check_inverse=False,
        )

    @classmethod
    def _candidate_models(cls):
        return {
            "LinearRegression": LinearRegression(),
            "RandomForest": cls._log_target(RandomForestRegressor(
                n_estimators=60, max_depth=16, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=1,
            )),
            "HistGradientBoosting": cls._log_target(HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.08, max_leaf_nodes=31,
                l2_regularization=0.1, random_state=RANDOM_STATE,
            )),
        }

    @staticmethod
    def _parameter_grids():
        # Every grid contains the candidate's initial configuration. This makes
        # the tuned result a fair comparison against the untuned starting point.
        return {
            "LinearRegression": {"regressor__fit_intercept": [True, False]},
            "RandomForest": {
                "regressor__n_estimators": [60, 80],
                "regressor__max_depth": [16, 24],
                "regressor__min_samples_leaf": [2],
            },
            "HistGradientBoosting": {
                "regressor__max_iter": [100, 150],
                "regressor__learning_rate": [0.08],
                "regressor__max_leaf_nodes": [31, 63],
                "regressor__l2_regularization": [0.1],
            },
        }

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test):
        try:
            if self.cv_folds < 2:
                raise ValueError("Cross-validation requires at least 2 folds.")
            if (np.asarray(y_train) <= 0).any() or (np.asarray(y_test) <= 0).any():
                raise ValueError("Log1p target transformation requires positive trip durations.")

            logger.info("Starting model comparison with %s-fold CV", self.cv_folds)
            candidates = self._candidate_models()
            scoring = {
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            }
            rows = []
            for name, model in candidates.items():
                logger.info("Evaluating candidate model: %s", name)
                start = time.perf_counter()
                cv_result = cross_validate(
                    model, X_train, y_train, cv=self.cv_folds, scoring=scoring,
                    n_jobs=1, return_train_score=False, return_estimator=False,
                )
                wall_seconds = time.perf_counter() - start
                rows.append({
                    "model": name,
                    "target_transformation": "none" if name == "LinearRegression" else "log1p",
                    "cv_mae_seconds": float(-np.mean(cv_result["test_mae"])),
                    "cv_mae_std_seconds": float(np.std(-cv_result["test_mae"])),
                    "cv_rmse_seconds": float(-np.mean(cv_result["test_rmse"])),
                    "cv_rmse_std_seconds": float(np.std(-cv_result["test_rmse"])),
                    "cv_r2": float(np.mean(cv_result["test_r2"])),
                    "mean_fit_time_seconds": float(np.mean(cv_result["fit_time"])),
                    "cv_wall_time_seconds": float(wall_seconds),
                })
                logger.info(
                    "%s: CV MAE=%.2f +/- %.2f sec | CV RMSE=%.2f +/- %.2f sec | CV R2=%.4f | CV wall time=%.2fs",
                    name, rows[-1]["cv_mae_seconds"], rows[-1]["cv_mae_std_seconds"],
                    rows[-1]["cv_rmse_seconds"], rows[-1]["cv_rmse_std_seconds"],
                    rows[-1]["cv_r2"], wall_seconds,
                )

            # MAE is the primary selection metric because it is an interpretable
            # typical absolute error and is less dominated by rare extreme trips.
            # RMSE remains a secondary metric to expose the large-error tail.
            comparison = pd.DataFrame(rows).sort_values(
                ["cv_mae_seconds", "cv_rmse_seconds"], ascending=[True, True]
            ).reset_index(drop=True)
            best_candidate_name = str(comparison.iloc[0]["model"])
            logger.info("Selected candidate by lowest mean CV MAE: %s", best_candidate_name)

            search = GridSearchCV(
                estimator=candidates[best_candidate_name],
                param_grid=self._parameter_grids()[best_candidate_name],
                scoring=scoring,
                refit="mae",
                cv=self.cv_folds,
                n_jobs=1,
                return_train_score=False,
                verbose=1,
            )
            tune_start = time.perf_counter()
            search.fit(X_train, y_train)
            tuning_wall_seconds = time.perf_counter() - tune_start
            best_model = search.best_estimator_
            best_index = int(search.best_index_)

            predictions = np.maximum(np.asarray(best_model.predict(X_test), dtype=float), 0.0)
            y_test_array = np.asarray(y_test, dtype=float)
            residuals = y_test_array - predictions
            squared_errors = residuals ** 2
            test_metrics = {
                "selection_metric": "mean cross-validation MAE (seconds); RMSE reported as a secondary tail-sensitive metric",
                "candidate_selected_before_tuning": best_candidate_name,
                "selected_model_after_tuning": best_candidate_name,
                "best_params": search.best_params_,
                "best_cv_mae_seconds_after_tuning": float(-search.best_score_),
                "best_cv_rmse_seconds_after_tuning": float(-search.cv_results_["mean_test_rmse"][best_index]),
                "test_mae_seconds": float(mean_absolute_error(y_test_array, predictions)),
                "test_rmse_seconds": float(np.sqrt(mean_squared_error(y_test_array, predictions))),
                "test_r2": float(r2_score(y_test_array, predictions)),
                "test_rmsle": float(np.sqrt(np.mean((np.log1p(y_test_array) - np.log1p(predictions)) ** 2))),
                "cv_folds": self.cv_folds,
                "train_rows": int(len(y_train)),
                "test_rows": int(len(y_test)),
                "target_transform": "LinearRegression uses original seconds; tree models use log1p during fitting and inverse-transform predictions to seconds",
                "tuning_wall_time_seconds": float(tuning_wall_seconds),
                "note": "Regression metrics; lower MAE/RMSE is better and higher R2 is better. Primary selection criterion is mean CV MAE.",
                "software_versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit_learn": sklearn.__version__,
                },
            }

            # Supplementary test-set diagnostics only. The full held-out test
            # result above remains the primary, untouched headline evaluation.
            long_trip_mask = y_test_array > 6 * 60 * 60
            under_six_mask = ~long_trip_mask
            top_n = min(10, len(squared_errors))
            top_indices = np.argsort(squared_errors)[-top_n:] if top_n else np.array([], dtype=int)
            test_tail = {
                "purpose": "Supplementary diagnostic only; does not replace the primary full-test metrics.",
                "six_hour_threshold_seconds": 21600,
                "test_trips_over_six_hours": int(long_trip_mask.sum()),
                "test_trips_at_or_below_six_hours": int(under_six_mask.sum()),
                "squared_error_share_from_trips_over_six_hours": float(squared_errors[long_trip_mask].sum() / squared_errors.sum()) if squared_errors.sum() else 0.0,
                "rmse_for_test_trips_at_or_below_six_hours_seconds_diagnostic_only": float(np.sqrt(np.mean(squared_errors[under_six_mask]))) if under_six_mask.any() else None,
                "r2_for_test_trips_at_or_below_six_hours_diagnostic_only": float(r2_score(y_test_array[under_six_mask], predictions[under_six_mask])) if under_six_mask.sum() >= 2 else None,
                "squared_error_share_from_ten_largest_absolute_errors": float(squared_errors[top_indices].sum() / squared_errors.sum()) if squared_errors.sum() else 0.0,
            }

            # Capture all grid candidates, not only the winning parameters.
            tuning_rows = []
            for i, params in enumerate(search.cv_results_["params"]):
                tuning_rows.append({
                    "params": json.dumps(params, sort_keys=True),
                    "cv_mae_seconds": float(-search.cv_results_["mean_test_mae"][i]),
                    "cv_rmse_seconds": float(-search.cv_results_["mean_test_rmse"][i]),
                    "cv_r2": float(search.cv_results_["mean_test_r2"][i]),
                    "is_best_by_mae": bool(i == best_index),
                })

            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            comparison.to_csv(self.artifacts_dir / "model_comparison.csv", index=False)
            pd.DataFrame(tuning_rows).to_csv(self.artifacts_dir / "grid_search_results.csv", index=False)
            joblib.dump(best_model, self.model_path)
            with open(self.artifacts_dir / "metrics.json", "w", encoding="utf-8") as file:
                json.dump(test_metrics, file, indent=4)
            with open(self.artifacts_dir / "test_tail_diagnostics.json", "w", encoding="utf-8") as file:
                json.dump(test_tail, file, indent=4)

            logger.info("Saved best model to %s", self.model_path)
            logger.info("Held-out test metrics: %s", test_metrics)
            logger.info("Supplementary tail diagnostics: %s", test_tail)
            print("\nMODEL COMPARISON (sorted by mean CV MAE; lower is better)")
            print(comparison.to_string(index=False))
            print("\nGRID SEARCH RESULTS")
            print(pd.DataFrame(tuning_rows).to_string(index=False))
            print("\nFINAL HELD-OUT TEST METRICS (all test rows)")
            for name, value in test_metrics.items():
                print(f"{name}: {value}")
            print("\nSUPPLEMENTARY TAIL DIAGNOSTICS (not the headline score)")
            for name, value in test_tail.items():
                print(f"{name}: {value}")
            return test_metrics
        except Exception as error:
            logger.exception("Model training/tuning failed")
            raise CustomException(error, sys) from error
