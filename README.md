# MARS-process

We provide a Multi-task machine learning-based ADs Risk Stratification (MARS) process tailored to few-shot learning to identify seven major risk modules, classify five risk subtypes, and predict multi-dimensional risk profiles of psychoactive pharmaceuticals. Specific files are shown as followed:
- `Task1_Risk_module_identification.py`:
- `Task2_Features_input_matrix_common.py`: provides shared configuration settings, input data processing, unsupervised feature extraction, model definitions, evaluation utilities, model artifact saving and loading, and SHAP analysis functions.
- `Task3_Risk_subtype_classification.py`: trains a five-class RealFormer classifier for risk-subtype classification and saves the trained model, dataset split, class probabilities for all samples, CLS embeddings, and test-set performance metrics.
- `Task4_Multi_module_risk_prediction.py`: independently trains a single-target ResNet prediction model for each risk indicator and saves the corresponding trained model, predictions for all samples, dataset split, and test-set performance metrics.
- `Task5_SHAP.py`: loads the saved classification and prediction models together with the shared feature cache, and then generates SHAP results for both classification and regression tasks without retraining the models.
