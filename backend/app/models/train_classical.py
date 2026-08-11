import os
import sys
import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train_classical")

def compute_class_specificity(y_true, y_pred, labels):
    """
    Computes specificity for each class in a multiclass/binary setting.
    Specificity = TN / (TN + FP)
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specificity_dict = {}
    for i, label in enumerate(labels):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - tp - fn - fp
        
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificity_dict[label] = specificity
    return specificity_dict

def get_metrics(y_true, y_pred, y_prob, labels):
    """
    Calculates Accuracy, Precision, Recall/Sensitivity, Specificity, F1-score, and ROC-AUC.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    
    # Specificity
    class_specs = compute_class_specificity(y_true, y_pred, labels=labels)
    macro_spec = sum(class_specs.values()) / len(class_specs) if class_specs else 0.0
    
    # ROC-AUC
    if len(labels) == 2:
        try:
            # y_prob is 2D probability array; use positive class probabilities
            roc_auc = roc_auc_score(y_true, y_prob[:, 1])
        except Exception:
            roc_auc = float("nan")
    else:
        try:
            # Multiclass OvR ROC-AUC
            roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        except Exception:
            roc_auc = float("nan")
            
    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "specificity_macro": macro_spec,
        "f1_macro": f1_macro,
        "precision_weighted": prec_weighted,
        "recall_weighted": rec_weighted,
        "f1_weighted": f1_weighted,
        "roc_auc": roc_auc,
        "class_specificity": class_specs
    }

def plot_evaluation(y_true, y_prob, y_pred, labels, target_name, output_dir):
    """
    Generates and saves the Confusion Matrix and ROC Curve plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues, values_format="d")
    plt.title(f"Confusion Matrix: {target_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{target_name}_confusion_matrix.png"), dpi=150)
    plt.close("all")
    
    # 2. ROC Curve
    plt.figure(figsize=(6, 5))
    if len(labels) == 2:
        # Binary target
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
            plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        except Exception as e:
            logger.warning(f"Could not plot ROC for binary target {target_name}: {e}")
    else:
        # Multiclass target: plot OvR curve for each class
        for i, class_label in enumerate(labels):
            try:
                # Binarize label for class i
                y_true_bin = (y_true == class_label).astype(int)
                fpr, tpr, _ = roc_curve(y_true_bin, y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f"Class {class_label} (AUC = {roc_auc:.3f})")
            except Exception as e:
                logger.warning(f"Could not plot ROC for class {class_label} of {target_name}: {e}")
        plt.plot([0, 1], [0, 1], color="grey", lw=2, linestyle="--")
        
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves: {target_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{target_name}_roc_curve.png"), dpi=150)
    plt.close("all")

def train_and_tune(target_name, X_train, y_train, X_val, y_val, labels):
    """
    Grid searches over Random Forest and XGBoost architectures, using F1-macro on the validation set.
    """
    logger.info(f"--- Hyperparameter Tuning for {target_name} ---")
    
    # Define hyperparameter grid
    rf_grid = []
    for n_est in [100, 200]:
        for depth in [5, 10, None]:
            for split in [2, 5]:
                rf_grid.append({
                    "n_estimators": n_est,
                    "max_depth": depth,
                    "min_samples_split": split
                })
                
    xgb_grid = []
    for n_est in [100, 200]:
        for depth in [3, 5, 8]:
            for lr in [0.05, 0.1]:
                xgb_grid.append({
                    "n_estimators": n_est,
                    "max_depth": depth,
                    "learning_rate": lr
                })
                
    best_val_f1 = -1.0
    best_config = None
    best_model_type = None
    
    is_binary = (len(labels) == 2)
    
    # 1. Evaluate Random Forest configurations
    for params in rf_grid:
        # Preprocessing + Model pipeline
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                **params
            ))
        ])
        
        pipeline.fit(X_train, y_train)
        val_preds = pipeline.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)
        
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_config = params
            best_model_type = "rf"
            
    # 2. Evaluate XGBoost configurations
    for params in xgb_grid:
        if is_binary:
            # Compute positive class scale weight
            pos_count = np.sum(y_train == 1)
            neg_count = np.sum(y_train == 0)
            scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0
            
            xgb = XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                **params
            )
            sample_weight = None
        else:
            # Multiclass XGBoost: compute sample weights to handle imbalances
            xgb = XGBClassifier(
                random_state=42,
                eval_metric="mlogloss",
                **params
            )
            sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
            
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", xgb)
        ])
        
        if sample_weight is not None:
            pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weight)
        else:
            pipeline.fit(X_train, y_train)
            
        val_preds = pipeline.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)
        
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_config = params
            best_model_type = "xgb"
            
    logger.info(f"Best Model for {target_name}: {best_model_type.upper()} with params {best_config} (Val F1-macro = {best_val_f1:.4f})")
    return best_model_type, best_config

def main():
    features_csv = r"d:\RadiGenRAG\data\processed\features_extracted.csv"
    split_info_json = r"d:\RadiGenRAG\data\processed\split_info.json"
    output_dir = r"d:\RadiGenRAG\data\processed"
    models_dir = r"d:\RadiGenRAG\models\classical"
    plots_dir = r"d:\RadiGenRAG\data\processed\classical_eval_plots"
    
    if not os.path.exists(features_csv) or not os.path.exists(split_info_json):
        logger.error("Missing features CSV or split info JSON. Execute feature extraction and split first.")
        sys.exit(1)
        
    # Load data
    df = pd.read_csv(features_csv)
    with open(split_info_json, "r") as f:
        splits = json.load(f)
        
    train_folders = splits["train_folders"]
    val_folders = splits["val_folders"]
    test_folders = splits["test_folders"]
    
    # Preprocess categorical features and set up target variables
    df_processed = df.copy()
    df_processed["Sex"] = df_processed["Sex"].map({"M": 1, "F": 0}).fillna(-1)
    df_processed["Age"] = pd.to_numeric(df_processed["Age"], errors="coerce")
    
    # Target Map Definitions
    # Grade: multiclass (Grades 2, 3, 4 -> 0, 1, 2)
    df_processed["target_grade"] = df_processed["WHO_CNS_Grade"].map({2: 0, 3: 1, 4: 2})
    # MGMT: binary (positive -> 1, negative -> 0)
    df_processed["target_mgmt"] = df_processed["MGMT_status"].map({"positive": 1, "negative": 0})
    # 1p19q: multiclass (intact -> 0, relative co-deletion -> 1, co-deletion -> 2)
    df_processed["target_1p19q"] = df_processed["1p19q"].map({"intact": 0, "relative co-deletion": 1, "co-deletion": 2})
    # IDH: binary (wildtype -> 0, mutated -> 1)
    df_processed["target_idh"] = df_processed["IDH"].apply(lambda x: 0 if str(x).strip().lower() == "wildtype" else 1)
    
    targets = {
        "WHO_CNS_Grade": {
            "col": "target_grade",
            "labels": [0, 1, 2],
            "label_names": ["Grade 2", "Grade 3", "Grade 4"],
            "save_file": "rf_grade.joblib" # Save file expected by PLAN
        },
        "MGMT_status": {
            "col": "target_mgmt",
            "labels": [0, 1],
            "label_names": ["Negative", "Positive"],
            "save_file": "xgb_mgmt.joblib"
        },
        "1p19q": {
            "col": "target_1p19q",
            "labels": [0, 1, 2],
            "label_names": ["Intact", "Relative Co-deletion", "Co-deletion"],
            "save_file": "xgb_1p19q.joblib"
        },
        "IDH": {
            "col": "target_idh",
            "labels": [0, 1],
            "label_names": ["Wildtype", "Mutated"],
            "save_file": "rf_idh.joblib"
        }
    }
    
    # Determine feature column names (exclude metadata and target labels)
    exclude_cols = [
        "patient_id", "folder_name", "WHO_CNS_Grade", "MGMT_status", "1p19q", "IDH",
        "target_grade", "target_mgmt", "target_1p19q", "target_idh"
    ]
    feature_cols = [col for col in df_processed.columns if col not in exclude_cols]
    logger.info(f"Using {len(feature_cols)} extracted radiomic and clinical features.")
    
    # Train/Val/Test subsets of Dataframe
    df_train = df_processed[df_processed["folder_name"].isin(train_folders)].dropna(subset=[t["col"] for t in targets.values()])
    df_val = df_processed[df_processed["folder_name"].isin(val_folders)].dropna(subset=[t["col"] for t in targets.values()])
    df_test = df_processed[df_processed["folder_name"].isin(test_folders)].dropna(subset=[t["col"] for t in targets.values()])
    
    # Combined Train+Val dataframe to retrain the final selected models
    df_train_val = pd.concat([df_train, df_val], axis=0)
    
    evaluation_report = {}
    
    for target_name, target_info in targets.items():
        col = target_info["col"]
        labels = target_info["labels"]
        
        # Prepare inputs
        X_train = df_train[feature_cols].values
        y_train = df_train[col].values.astype(int)
        
        X_val = df_val[feature_cols].values
        y_val = df_val[col].values.astype(int)
        
        X_test = df_test[feature_cols].values
        y_test = df_test[col].values.astype(int)
        
        X_train_val = df_train_val[feature_cols].values
        y_train_val = df_train_val[col].values.astype(int)
        
        # 1. Hyperparameter tuning using Train and Validation sets
        best_model_type, best_params = train_and_tune(target_name, X_train, y_train, X_val, y_val, labels)
        
        # 2. Re-fit final model on Train + Val combined using the best configuration
        is_binary = (len(labels) == 2)
        if best_model_type == "rf":
            clf = RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                **best_params
            )
            sample_weight = None
        else:
            if is_binary:
                pos_count = np.sum(y_train_val == 1)
                neg_count = np.sum(y_train_val == 0)
                scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0
                
                clf = XGBClassifier(
                    random_state=42,
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    **best_params
                )
                sample_weight = None
            else:
                clf = XGBClassifier(
                    random_state=42,
                    eval_metric="mlogloss",
                    **best_params
                )
                sample_weight = compute_sample_weight(class_weight="balanced", y=y_train_val)
                
        final_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clf)
        ])
        
        logger.info(f"Re-fitting final model for {target_name} on Train + Validation combined...")
        if sample_weight is not None:
            final_pipeline.fit(X_train_val, y_train_val, classifier__sample_weight=sample_weight)
        else:
            final_pipeline.fit(X_train_val, y_train_val)
            
        # 3. Save Final Model Pipeline
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, target_info["save_file"])
        joblib.dump(final_pipeline, model_path)
        logger.info(f"Saved best model pipeline to: {model_path}")
        
        # 4. Generate Final Predictions
        train_val_preds = final_pipeline.predict(X_train_val)
        train_val_probs = final_pipeline.predict_proba(X_train_val)
        
        test_preds = final_pipeline.predict(X_test)
        test_probs = final_pipeline.predict_proba(X_test)
        
        # 5. Evaluate Metrics
        train_val_metrics = get_metrics(y_train_val, train_val_preds, train_val_probs, labels)
        test_metrics = get_metrics(y_test, test_preds, test_probs, labels)
        
        evaluation_report[target_name] = {
            "model_type": best_model_type,
            "hyperparameters": best_params,
            "train_val_metrics": train_val_metrics,
            "test_metrics": test_metrics
        }
        
        logger.info(f"=== {target_name} Test Results ===")
        logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"  F1-macro: {test_metrics['f1_macro']:.4f}")
        logger.info(f"  F1-weighted: {test_metrics['f1_weighted']:.4f}")
        logger.info(f"  Specificity (macro): {test_metrics['specificity_macro']:.4f}")
        logger.info(f"  ROC-AUC: {test_metrics['roc_auc']:.4f}")
        
        # 6. Plot Evaluation Visuals
        plot_evaluation(y_test, test_probs, test_preds, labels, target_name, plots_dir)
        logger.info(f"Saved evaluation plots for {target_name} to {plots_dir}")
        
    # Write summary evaluation report
    report_md_path = os.path.join(output_dir, "classical_evaluation_report.md")
    with open(report_md_path, "w") as f:
        f.write("# RadiGenRAG-Oncology: Classical ML Baseline Evaluation Report\n\n")
        f.write("This report summarizes the baseline model architectures, optimized parameters, and evaluation metrics for predictions of WHO CNS Grade, MGMT status, 1p/19q co-deletion, and IDH status.\n\n")
        
        for target, rep in evaluation_report.items():
            f.write(f"## Target: {target}\n")
            f.write(f"- **Selected Classifier**: {rep['model_type'].upper()}\n")
            f.write(f"- **Optimized Parameters**: `{json.dumps(rep['hyperparameters'])}`\n\n")
            
            f.write("### Performance Metrics Comparison\n\n")
            f.write("| Metric | Train + Val Set (Combined) | Test Set (Held-out) |\n")
            f.write("| :--- | :---: | :---: |\n")
            f.write(f"| Accuracy | {rep['train_val_metrics']['accuracy']:.4f} | {rep['test_metrics']['accuracy']:.4f} |\n")
            f.write(f"| F1-score (macro) | {rep['train_val_metrics']['f1_macro']:.4f} | {rep['test_metrics']['f1_macro']:.4f} |\n")
            f.write(f"| F1-score (weighted) | {rep['train_val_metrics']['f1_weighted']:.4f} | {rep['test_metrics']['f1_weighted']:.4f} |\n")
            f.write(f"| Recall/Sensitivity (macro) | {rep['train_val_metrics']['recall_macro']:.4f} | {rep['test_metrics']['recall_macro']:.4f} |\n")
            f.write(f"| Specificity (macro) | {rep['train_val_metrics']['specificity_macro']:.4f} | {rep['test_metrics']['specificity_macro']:.4f} |\n")
            f.write(f"| ROC-AUC | {rep['train_val_metrics']['roc_auc']:.4f} | {rep['test_metrics']['roc_auc']:.4f} |\n\n")
            
            f.write("### Test Class-Wise Specificity\n\n")
            f.write("| Class Label | Class Name | Specificity |\n")
            f.write("| :---: | :--- | :---: |\n")
            t_info = targets[target]
            for val, name in zip(t_info["labels"], t_info["label_names"]):
                spec_val = rep["test_metrics"]["class_specificity"].get(val, 0.0)
                f.write(f"| {val} | {name} | {spec_val:.4f} |\n")
            f.write("\n---\n\n")
            
    logger.info(f"Successfully generated summary report at: {report_md_path}")

if __name__ == "__main__":
    main()
