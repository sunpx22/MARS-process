from __future__ import annotations

from Task2_Features_input_matrix_common import (
    INPUT_SCENARIO,
    OUTPUT_DIR,
    SHAP_OUTPUT_DIR,
    append_text_and_flush,
    generate_classification_shap_results,
    generate_regression_shap_results,
    load_classification_artifact,
    load_project_data,
    load_regression_artifact,
    load_shared_feature_bundle,
)


SHAP_LOG_TXT = OUTPUT_DIR / f"shap_run_log_scenario_{INPUT_SCENARIO}.txt"


def main() -> None:
    project_data = load_project_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SHAP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # SHAP must explain the same saved models and shared features; this script does not retrain any model.
    shared_features = load_shared_feature_bundle(project_data.ordered_sample_ids)
    classification_result = load_classification_artifact(shared_features)

    SHAP_LOG_TXT.write_text(
        "\n".join(
            [
                "SHAP TASK: ORIGINAL-FEATURE GRADIENT SHAP",
                f"Input scenario: {INPUT_SCENARIO} ({project_data.scenario_name})",
                "This task loads saved classification/regression models and does not retrain them.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    classification_shap_dir = generate_classification_shap_results(
        classification_result=classification_result,
        shared_features=shared_features,
        y_class=project_data.y_class,
        ordered_sample_ids=project_data.ordered_sample_ids,
        metadata=project_data.metadata,
    )
    append_text_and_flush(
        SHAP_LOG_TXT,
        f"Classification SHAP results saved to: {classification_shap_dir}",
    )
    print("Classification SHAP analysis completed.")

    target_names = [str(name) for name in project_data.tables["regression_cols"]]
    for target_index, target_name in enumerate(target_names):
        regression_result = load_regression_artifact(
            target_name=target_name,
            expected_input_dim=shared_features.x_flat.shape[1],
        )
        if int(regression_result["target_index"]) != target_index:
            raise ValueError(
                f"The target_index stored in regression model '{target_name}' does not match the current regression-table column order."
            )
        target_shap_dir = generate_regression_shap_results(
            regression_result=regression_result,
            shared_features=shared_features,
            y_target=project_data.y_reg[:, target_index],
            ordered_sample_ids=project_data.ordered_sample_ids,
            metadata=project_data.metadata,
        )
        append_text_and_flush(
            SHAP_LOG_TXT,
            f"Regression SHAP results saved | target = {target_name}: {target_shap_dir}",
        )
        print(f"Regression SHAP analysis completed: {target_name}")

    append_text_and_flush(SHAP_LOG_TXT, "All SHAP tasks completed.")
    print("All SHAP tasks completed.")
    print(f"Run log: {SHAP_LOG_TXT}")
    print(f"Results directory: {SHAP_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
