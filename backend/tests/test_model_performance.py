import os
import sys
import unittest
import joblib
import numpy as np

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

class TestModelPerformance(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.models_dir = r"d:\RadiGenRAG\models\classical"
        cls.plots_dir = r"d:\RadiGenRAG\data\processed\classical_eval_plots"
        cls.model_files = {
            "WHO_CNS_Grade": "rf_grade.joblib",
            "MGMT_status": "xgb_mgmt.joblib",
            "1p19q": "xgb_1p19q.joblib",
            "IDH": "rf_idh.joblib"
        }

    def test_models_exist(self):
        """Verifies that all baseline model checkpoints have been saved."""
        for target, filename in self.model_files.items():
            model_path = os.path.join(self.models_dir, filename)
            self.assertTrue(
                os.path.exists(model_path), 
                f"Model checkpoint for {target} not found at {model_path}"
            )

    def test_model_loading_and_inference(self):
        """Verifies that saved models load and can run inference on dummy features."""
        for target, filename in self.model_files.items():
            model_path = os.path.join(self.models_dir, filename)
            
            # Load the pipeline
            pipeline = joblib.load(model_path)
            self.assertIsNotNone(pipeline)
            self.assertTrue(hasattr(pipeline, "predict"))
            self.assertTrue(hasattr(pipeline, "predict_proba"))
            
            # Inspect the expected number of features from scaler
            scaler = pipeline.named_steps["scaler"]
            num_features = scaler.n_features_in_
            self.assertTrue(num_features > 0, f"Scaler in {filename} reports 0 features.")
            
            # Create a mock feature vector
            mock_X = np.random.rand(1, num_features)
            
            # Run prediction and probability estimation
            pred = pipeline.predict(mock_X)
            prob = pipeline.predict_proba(mock_X)
            
            # Assertions on shapes and values
            self.assertEqual(pred.shape, (1,))
            self.assertEqual(prob.ndim, 2)
            self.assertEqual(prob.shape[0], 1)
            
            # Probs must sum to 1.0
            self.assertAlmostEqual(np.sum(prob[0]), 1.0, places=5)
            
            # Pred index must be valid based on target classes
            num_classes = prob.shape[1]
            self.assertTrue(pred[0] in range(num_classes))
            logger_msg = f"Model {filename} loaded successfully. Inferred mock sample as class {pred[0]} with classes count: {num_classes}."
            print(logger_msg)

    def test_evaluation_plots_exist(self):
        """Verifies that evaluation plots (Confusion Matrix and ROC curves) are saved."""
        for target in self.model_files.keys():
            cm_path = os.path.join(self.plots_dir, f"{target}_confusion_matrix.png")
            roc_path = os.path.join(self.plots_dir, f"{target}_roc_curve.png")
            
            self.assertTrue(
                os.path.exists(cm_path),
                f"Confusion matrix plot for {target} missing at {cm_path}"
            )
            self.assertTrue(
                os.path.exists(roc_path),
                f"ROC curve plot for {target} missing at {roc_path}"
            )

if __name__ == "__main__":
    unittest.main()
