from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.logger import logger


class TrainPipeline:
    """Run Units 4 and 5 in the course's prescribed order."""

    def run(self):
        logger.info("========== TAXI TRIP DURATION TRAINING STARTED ==========")
        train_path, test_path = DataIngestion().initiate_data_ingestion()
        X_train, y_train, X_test, y_test = DataTransformation().initiate_data_transformation(
            train_path, test_path
        )
        results = ModelTrainer().initiate_model_trainer(X_train, y_train, X_test, y_test)
        logger.info("========== TRAINING FINISHED SUCCESSFULLY ==========")
        print("\nCreated artifacts:")
        print("  artifacts/train.csv")
        print("  artifacts/test.csv")
        print("  artifacts/preprocessor.pkl")
        print("  artifacts/model.pkl")
        print("  artifacts/model_comparison.csv")
        print("  artifacts/metrics.json")
        print("  artifacts/data_quality_report.json")
        print("  artifacts/grid_search_results.csv")
        print("  artifacts/test_tail_diagnostics.json")
        return results


if __name__ == "__main__":
    TrainPipeline().run()
