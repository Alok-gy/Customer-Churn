"""End-to-end runner: preprocess -> classical ML -> TensorFlow ANN -> evaluation."""

from src.evaluate import evaluate_all_models
from src.preprocess import run_preprocessing
from src.train_ann import train_ann_model
from src.train_ml import train_classical_models


def main() -> None:
    print("Step 1/4: Preprocessing & stratified train/val/test split...")
    run_preprocessing()

    print("\nStep 2/4: Training classical ML models (LogReg, Random Forest, XGBoost)...")
    train_classical_models()

    print("\nStep 3/4: Training TensorFlow/Keras ANN...")
    train_ann_model()

    print("\nStep 4/4: Evaluating all models on held-out test set...")
    evaluate_all_models()


if __name__ == "__main__":
    main()
