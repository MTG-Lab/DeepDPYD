#!/usr/bin/env python3

# ============================================================
# Train and evaluate the final ANN model using NTv3 embeddings
#
# The training dataset is used for stratified 10-fold
# cross-validation. A new ANN model is then trained using the
# full training dataset and evaluated on the predefined
# validation and blind test datasets.
# ============================================================


import argparse
import gc
import json
import platform
from pathlib import Path
import random
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Dropout
from tensorflow.keras.regularizers import l2


# ============================================================
# Default settings
# ============================================================

METADATA_FILE = Path("results/Final_DPYD_variant_ALL_NTv3_data.csv")
EMBEDDING_FILE = Path("results/DPYD_NTv3_post_train_embeddings.npz")
RESULTS_DIR = Path("results/model_training")

EMBEDDING_KEY = "delta_post_train_embed"

DATASET_COLUMN = "Dataset"
LABEL_COLUMN = "Label"

TRAINING_LABEL = "Training"
VALIDATION_LABEL = "Validation"
TEST_LABEL = "Test"

HIDDEN_UNITS_1 = 128
HIDDEN_UNITS_2 = 64
DROPOUT_RATE = 0.4
L2_STRENGTH = 1e-5
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 21

N_SPLITS = 10
SEED = 42


METRIC_COLUMNS = [
    "Accuracy",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F1",
    "MCC",
    "ROC_AUC",
]


# ============================================================
# TensorFlow setup
# ============================================================

def configure_tensorflow(seed):
    gpus = tf.config.list_physical_devices("GPU")

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    tf.keras.utils.set_random_seed(seed)

    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    tf.keras.backend.clear_session()
    gc.collect()

    return gpus


# ============================================================
# Load data
# ============================================================

def load_data(
    metadata_file,
    embedding_file,
    embedding_key,
    dataset_column,
    label_column,
    training_label,
    validation_label,
    test_label,
):
    metadata = pd.read_csv(metadata_file)

    # Check required columns
    required_columns = [dataset_column, label_column]

    for column in required_columns:
        if column not in metadata.columns:
            raise ValueError(f"Column '{column}' was not found in {metadata_file}")

    # Check labels
    if metadata[label_column].isna().any():
        raise ValueError("Missing values were found in the label column")

    labels = metadata[label_column].astype(np.float32).to_numpy()

    if not np.isfinite(labels).all():
        raise ValueError("The label column contains NaN or infinite values")

    if np.any((labels < 0) | (labels > 1)):
        raise ValueError("Labels must be between 0 and 1")

    # Load NTv3 embeddings
    with np.load(embedding_file) as embedding_data:

        if embedding_key not in embedding_data.files:
            raise KeyError(
                f"Embedding key '{embedding_key}' was not found in {embedding_file}\n"
                f"Available keys: {embedding_data.files}"
            )

        embeddings = embedding_data[embedding_key].astype(np.float32)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected a 2D embedding matrix, but received {embeddings.shape}"
        )

    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata rows: {len(metadata)}\n"
            f"Embedding rows: {embeddings.shape[0]}"
        )

    if not np.isfinite(embeddings).all():
        invalid_rows = np.where(~np.isfinite(embeddings).all(axis=1))[0]

        raise ValueError(
            f"{len(invalid_rows)} embedding rows contain NaN or infinite values\n"
            f"First invalid rows: {invalid_rows[:20].tolist()}"
        )

    # Create predefined datasets
    dataset_values = metadata[dataset_column].astype(str).to_numpy()

    train_mask = dataset_values == training_label
    val_mask = dataset_values == validation_label
    test_mask = dataset_values == test_label

    if not train_mask.any():
        raise ValueError(f"No rows were found for dataset '{training_label}'")

    if not val_mask.any():
        raise ValueError(f"No rows were found for dataset '{validation_label}'")

    if not test_mask.any():
        raise ValueError(f"No rows were found for dataset '{test_label}'")

    X_train = embeddings[train_mask]
    X_val = embeddings[val_mask]
    X_test = embeddings[test_mask]

    y_train = labels[train_mask]
    y_val = labels[val_mask]
    y_test = labels[test_mask]

    # Validation and test datasets should contain binary labels
    if not set(np.unique(y_val)).issubset({0.0, 1.0}):
        raise ValueError("Validation labels must contain only 0 and 1")

    if not set(np.unique(y_test)).issubset({0.0, 1.0}):
        raise ValueError("Test labels must contain only 0 and 1")

    return {
        "metadata": metadata,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
    
# ============================================================
# Print dataset information
# ============================================================

def print_dataset_summary(name, X, y):
    class_counts = np.bincount(y.astype(int), minlength=2)

    print("\n" + name)
    print("-" * 50)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Class 0:", class_counts[0])
    print("Class 1:", class_counts[1])


# ============================================================
# ANN model
# ============================================================

def build_model(
    input_dim,
    hidden_units_1,
    hidden_units_2,
    dropout_rate,
    l2_strength,
    learning_rate,
    seed,
):
    tf.keras.utils.set_random_seed(seed)

    model = Sequential(
        [
            Input(
                shape=(input_dim,),
                name="NTv3_delta_embedding",
            ),

            Dense(
                hidden_units_1,
                activation="relu",
                kernel_regularizer=l2(l2_strength),
            ),
            BatchNormalization(),
            Dropout(dropout_rate),

            Dense(
                hidden_units_2,
                activation="relu",
                kernel_regularizer=l2(l2_strength),
            ),
            BatchNormalization(),
            Dropout(dropout_rate),

            Dense(
                2,
                activation="softmax",
                name="class_probability",
            ),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


# ============================================================
# Model evaluation
# ============================================================

def evaluate_model(model, X, y, dataset_name):
    probabilities = model.predict(X, verbose=0)

    predictions = np.argmax(
        probabilities,
        axis=1,
    ).astype(np.int32)

    positive_probability = probabilities[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    if (tn + fp) > 0:
        specificity = tn / (tn + fp)
    else:
        specificity = np.nan

    if len(np.unique(y)) == 2:
        roc_auc = roc_auc_score(
            y,
            positive_probability,
        )
    else:
        roc_auc = np.nan

    results = {
        "Dataset": dataset_name,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y,
            predictions,
            zero_division=0,
        ),
        "Sensitivity": recall_score(
            y,
            predictions,
            zero_division=0,
        ),
        "Specificity": specificity,
        "F1": f1_score(
            y,
            predictions,
            zero_division=0,
        ),
        "MCC": matthews_corrcoef(
            y,
            predictions,
        ),
        "ROC_AUC": roc_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    return results, predictions, probabilities


# ============================================================
# 10-fold cross-validation
# ============================================================

def run_cross_validation(
    X_train,
    y_train,
    n_splits,
    hidden_units_1,
    hidden_units_2,
    dropout_rate,
    l2_strength,
    learning_rate,
    batch_size,
    epochs,
    seed,
):
    # Convert training labels to binary labels
    # This reproduces the original analysis
    y_cv = np.asarray(y_train).astype(int)

    class_counts = np.bincount(
        y_cv,
        minlength=2,
    )

    if class_counts.min() < n_splits:
        raise ValueError(
            f"Each class must contain at least {n_splits} variants "
            f"for {n_splits}-fold cross-validation\n"
            f"Class counts: {class_counts.tolist()}"
        )

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    fold_results = []

    for fold, (train_index, val_index) in enumerate(
        skf.split(X_train, y_cv),
        start=1,
    ):
        print("\n" + "=" * 70)
        print(f"Fold {fold}/{n_splits}")
        print("=" * 70)

        # Split fold data
        X_fold_train = X_train[train_index]
        X_fold_val = X_train[val_index]

        y_fold_train = y_cv[train_index]
        y_fold_val = y_cv[val_index]

        # Convert labels to one-hot encoding
        y_fold_train_softmax = tf.keras.utils.to_categorical(
            y_fold_train,
            num_classes=2,
        )

        y_fold_val_softmax = tf.keras.utils.to_categorical(
            y_fold_val,
            num_classes=2,
        )

        # Reset TensorFlow state
        tf.keras.backend.clear_session()

        random.seed(seed + fold)
        np.random.seed(seed + fold)
        tf.random.set_seed(seed + fold)

        gc.collect()

        # Build model
        model = build_model(
            input_dim=X_train.shape[1],
            hidden_units_1=hidden_units_1,
            hidden_units_2=hidden_units_2,
            dropout_rate=dropout_rate,
            l2_strength=l2_strength,
            learning_rate=learning_rate,
            seed=seed + fold,
        )

        # Train model
        model.fit(
            X_fold_train,
            y_fold_train_softmax,
            batch_size=batch_size,
            epochs=epochs,
            verbose=0,
        )

        # Predict held-out fold
        y_prob = model.predict(
            X_fold_val,
            verbose=0,
        )

        y_prob_positive = y_prob[:, 1]

        y_pred = np.argmax(
            y_prob,
            axis=1,
        )

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_fold_val,
            y_pred,
            labels=[0, 1],
        ).ravel()

        # Calculate metrics
        accuracy = accuracy_score(
            y_fold_val,
            y_pred,
        )

        precision = precision_score(
            y_fold_val,
            y_pred,
            zero_division=0,
        )

        sensitivity = recall_score(
            y_fold_val,
            y_pred,
            zero_division=0,
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        )

        f1 = f1_score(
            y_fold_val,
            y_pred,
            zero_division=0,
        )

        mcc = matthews_corrcoef(
            y_fold_val,
            y_pred,
        )

        roc_auc = roc_auc_score(
            y_fold_val,
            y_prob_positive,
        )

        # Store results
        results = {
            "Fold": fold,
            "Dataset": f"Fold {fold}",
            "Accuracy": accuracy,
            "Precision": precision,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "F1": f1,
            "MCC": mcc,
            "ROC_AUC": roc_auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        }

        fold_results.append(results)

        print(f"Accuracy    : {accuracy:.4f}")
        print(f"Precision   : {precision:.4f}")
        print(f"Sensitivity : {sensitivity:.4f}")
        print(f"Specificity : {specificity:.4f}")
        print(f"F1          : {f1:.4f}")
        print(f"MCC         : {mcc:.4f}")
        print(f"ROC-AUC     : {roc_auc:.4f}")

        del model

        tf.keras.backend.clear_session()
        gc.collect()

    cv_results = pd.DataFrame(fold_results)

    cv_results = cv_results[
        [
            "Fold",
            "Dataset",
            *METRIC_COLUMNS,
            "TN",
            "FP",
            "FN",
            "TP",
        ]
    ]

    return cv_results


# ============================================================
# Prediction table
# ============================================================

def build_prediction_table(
    metadata,
    mask,
    y_true,
    y_pred,
    probabilities,
):
    row_indices = np.where(mask)[0]

    possible_variant_columns = [
        "CHROM",
        "Chr",
        "Chromosome",
        "chrom",
        "POS",
        "REF",
        "ALT",
        "rsID",
        "RSID",
        "Variant",
    ]

    variant_columns = [
        column
        for column in possible_variant_columns
        if column in metadata.columns
    ]

    prediction_table = (
        metadata.loc[mask, variant_columns]
        .copy()
        .reset_index(drop=True)
    )

    prediction_table.insert(
        0,
        "Metadata_index",
        row_indices,
    )

    prediction_table["True_label"] = y_true
    prediction_table["Predicted_label"] = y_pred
    prediction_table["Probability_class_0"] = probabilities[:, 0]
    prediction_table["Probability_class_1"] = probabilities[:, 1]

    return prediction_table


# ============================================================
# Save settings and software versions
# ============================================================

def save_run_information(
    results_dir,
    settings,
    gpus,
):
    with open(
        results_dir / "ANN_model_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            settings,
            file,
            indent=2,
        )

    environment = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "gpu_devices": [gpu.name for gpu in gpus],
    }

    with open(
        results_dir / "ANN_environment.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            environment,
            file,
            indent=2,
        )


# ============================================================
# Main training workflow
# ============================================================

def run_training(
    metadata_file,
    embedding_file,
    results_dir,
    embedding_key,
    dataset_column,
    label_column,
    training_label,
    validation_label,
    test_label,
    hidden_units_1,
    hidden_units_2,
    dropout_rate,
    l2_strength,
    learning_rate,
    batch_size,
    epochs,
    n_splits,
    seed,
):
    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    gpus = configure_tensorflow(seed)

    print("TensorFlow version:", tf.__version__)
    print("GPUs detected:", gpus)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    data = load_data(
        metadata_file=metadata_file,
        embedding_file=embedding_file,
        embedding_key=embedding_key,
        dataset_column=dataset_column,
        label_column=label_column,
        training_label=training_label,
        validation_label=validation_label,
        test_label=test_label,
    )

    print_dataset_summary(
        "Training set",
        data["X_train"],
        data["y_train"],
    )

    print_dataset_summary(
        "Validation set",
        data["X_val"],
        data["y_val"],
    )

    print_dataset_summary(
        "Test set",
        data["X_test"],
        data["y_test"],
    )

    # --------------------------------------------------------
    # 10-fold cross-validation using training data only
    # --------------------------------------------------------

    print(
        "\nRunning stratified "
        f"{n_splits}-fold cross-validation "
        "using the training set only..."
    )

    cv_results = run_cross_validation(
        X_train=data["X_train"],
        y_train=data["y_train"],
        n_splits=n_splits,
        hidden_units_1=hidden_units_1,
        hidden_units_2=hidden_units_2,
        dropout_rate=dropout_rate,
        l2_strength=l2_strength,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
    )

    cv_results.to_csv(
        results_dir / "ANN_10fold_CV_results.csv",
        index=False,
    )

    cv_summary = (
        cv_results[METRIC_COLUMNS]
        .agg(
            [
                "mean",
                "std",
                "min",
                "max",
            ]
        )
        .T
        .rename(
            columns={
                "mean": "Mean",
                "std": "SD",
                "min": "Min",
                "max": "Max",
            }
        )
    )

    cv_summary.to_csv(
        results_dir / "ANN_10fold_CV_summary.csv"
    )

    print("\n10-fold cross-validation summary")
    print("=" * 70)
    print(cv_summary.round(4))

    print("\nMean ± SD")
    print("=" * 70)

    for metric in METRIC_COLUMNS:
        metric_mean = cv_results[metric].mean()
        metric_sd = cv_results[metric].std()

        print(
            f"{metric:<12}: "
            f"{metric_mean:.4f} ± {metric_sd:.4f}"
        )

    # --------------------------------------------------------
    # Train final model using the full training dataset
    # --------------------------------------------------------

    tf.keras.backend.clear_session()
    gc.collect()

    final_model = build_model(
        input_dim=data["X_train"].shape[1],
        hidden_units_1=hidden_units_1,
        hidden_units_2=hidden_units_2,
        dropout_rate=dropout_rate,
        l2_strength=l2_strength,
        learning_rate=learning_rate,
        seed=seed,
    )

    print("\nFinal ANN architecture")
    print("=" * 70)

    final_model.summary()
    
    # --------------------------------------------------------
    # Prepare labels for final model
    # --------------------------------------------------------
    

    y_train = np.asarray(
        data["y_train"],
        dtype=np.float32,
    ).reshape(-1)
    
    y_val = np.asarray(
        data["y_val"],
        dtype=np.float32,
    ).reshape(-1)
    
    y_test = np.asarray(
        data["y_test"],
        dtype=np.float32,
    ).reshape(-1)
    
    
    # Preserve continuous training labels
    y_train_softmax = np.column_stack([
        1.0 - y_train,
        y_train,
    ]).astype(np.float32)
    
    
    # Validation and test labels are binary, but this formulation
    # is equivalent to one-hot encoding and matches the original code
    y_val_softmax = np.column_stack([
        1.0 - y_val,
        y_val,
    ]).astype(np.float32)
    
    y_test_softmax = np.column_stack([
        1.0 - y_test,
        y_test,
    ]).astype(np.float32)
    
    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------
    
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    tf.keras.backend.clear_session()
    
    
    # --------------------------------------------------------
    # Build final model
    # --------------------------------------------------------
    
    final_model = tf.keras.Sequential([
    
        tf.keras.layers.Input(
            shape=(data["X_train"].shape[1],)
        ),
    
        tf.keras.layers.Dense(
            units=hidden_units_1,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(
                l2_strength
            ),
        ),
    
        tf.keras.layers.BatchNormalization(),
    
        tf.keras.layers.Dropout(
            dropout_rate
        ),
    
        tf.keras.layers.Dense(
            units=hidden_units_2,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(
                l2_strength
            ),
        ),
    
        tf.keras.layers.BatchNormalization(),
    
        tf.keras.layers.Dropout(
            dropout_rate
        ),
    
        tf.keras.layers.Dense(
            units=2,
            activation="softmax",
            name="class_probability",
        ),
    ])
    
    
    # --------------------------------------------------------
    # Compile final model
    # --------------------------------------------------------
    
    final_model.compile(
    
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
    
        loss=tf.keras.losses.CategoricalCrossentropy(),
    
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(
                name="accuracy"
            )
        ]
    )
    
    
    # --------------------------------------------------------
    # Train final model
    # --------------------------------------------------------
    
    history = final_model.fit(
    
        data["X_train"],
        y_train_softmax,
    
        validation_data=(
            data["X_val"],
            y_val_softmax,
        ),
    
        batch_size=batch_size,
        epochs=epochs,
    
        verbose=1,
    )
    # --------------------------------------------------------
    # Evaluate validation and blind test datasets
    # --------------------------------------------------------

    validation_results, y_val_pred, y_val_prob = evaluate_model(
        final_model,
        data["X_val"],
        data["y_val"],
        dataset_name=validation_label,
    )

    test_results, y_test_pred, y_test_prob = evaluate_model(
        final_model,
        data["X_test"],
        data["y_test"],
        dataset_name=test_label,
    )

    final_results = pd.DataFrame(
        [
            validation_results,
            test_results,
        ]
    )

    final_results.to_csv(
        results_dir / "ANN_validation_test_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save individual predictions
    # --------------------------------------------------------

    validation_predictions = build_prediction_table(
        metadata=data["metadata"],
        mask=data["val_mask"],
        y_true=data["y_val"],
        y_pred=y_val_pred,
        probabilities=y_val_prob,
    )

    validation_predictions.to_csv(
        results_dir / "ANN_validation_predictions.csv",
        index=False,
    )

    test_predictions = build_prediction_table(
        metadata=data["metadata"],
        mask=data["test_mask"],
        y_true=data["y_test"],
        y_pred=y_test_pred,
        probabilities=y_test_prob,
    )

    test_predictions.to_csv(
        results_dir / "ANN_test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save model and training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history.history)

    history_df.insert(
        0,
        "Epoch",
        np.arange(1, len(history_df) + 1),
    )

    history_df.to_csv(
        results_dir / "ANN_training_history.csv",
        index=False,
    )

    final_model.save(
        results_dir / "ANN_final_model.keras"
    )

    settings = {
        "metadata_file": str(metadata_file),
        "embedding_file": str(embedding_file),
        "results_dir": str(results_dir),
        "embedding_key": embedding_key,
        "dataset_column": dataset_column,
        "label_column": label_column,
        "training_label": training_label,
        "validation_label": validation_label,
        "test_label": test_label,
        "hidden_units_1": hidden_units_1,
        "hidden_units_2": hidden_units_2,
        "dropout_rate": dropout_rate,
        "l2_strength": l2_strength,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs,
        "n_splits": n_splits,
        "seed": seed,
    }

    save_run_information(
        results_dir=results_dir,
        settings=settings,
        gpus=gpus,
    )

    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print("\nFinal evaluation")
    print("=" * 70)

    print(
        final_results[
            [
                "Dataset",
                *METRIC_COLUMNS,
            ]
        ].round(4)
    )

    print("\nValidation confusion matrix")
    print(
        np.array(
            [
                [
                    validation_results["TN"],
                    validation_results["FP"],
                ],
                [
                    validation_results["FN"],
                    validation_results["TP"],
                ],
            ]
        )
    )

    print("\nTest confusion matrix")
    print(
        np.array(
            [
                [
                    test_results["TN"],
                    test_results["FP"],
                ],
                [
                    test_results["FN"],
                    test_results["TP"],
                ],
            ]
        )
    )

    print("\nResults saved to:", results_dir)

    return {
        "cv_results": cv_results,
        "cv_summary": cv_summary,
        "final_results": final_results,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "history": history_df,
        "model": final_model,
    }


# ============================================================
# Command-line arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate the final ANN model "
            "using NTv3 delta embeddings"
        )
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=METADATA_FILE,
    )

    parser.add_argument(
        "--embeddings",
        type=Path,
        default=EMBEDDING_FILE,
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
    )

    parser.add_argument(
        "--embedding-key",
        default=EMBEDDING_KEY,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=DROPOUT_RATE,
    )

    parser.add_argument(
        "--l2",
        type=float,
        default=L2_STRENGTH,
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=N_SPLITS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    return parser.parse_args()


# ============================================================
# Run script
# ============================================================

def main():
    args = parse_args()

    run_training(
        metadata_file=args.metadata,
        embedding_file=args.embeddings,
        results_dir=args.results_dir,
        embedding_key=args.embedding_key,
        dataset_column=DATASET_COLUMN,
        label_column=LABEL_COLUMN,
        training_label=TRAINING_LABEL,
        validation_label=VALIDATION_LABEL,
        test_label=TEST_LABEL,
        hidden_units_1=HIDDEN_UNITS_1,
        hidden_units_2=HIDDEN_UNITS_2,
        dropout_rate=args.dropout,
        l2_strength=args.l2,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        n_splits=args.n_splits,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()