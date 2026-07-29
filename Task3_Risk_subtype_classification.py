from __future__ import annotations

from pathlib import Path

from Task2_Features_input_matrix_common import (
    CLASSIFICATION_ARTIFACT_PATH,
    FIXED_CLASSIFICATION_SPLIT_SEED,
    INPUT_SCENARIO,
    OUTPUT_DIR,
    append_text_and_flush,
    format_classification_test_metrics,
    get_or_create_shared_feature_bundle,
    load_project_data,
    save_classification_artifact,
    train_fixed_classification,
)


CLASSIFICATION_METRICS_TXT = OUTPUT_DIR / (
    f"classification_test_metrics_scenario_{INPUT_SCENARIO}.txt"
)


def main() -> None:
    project_data = load_project_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # The first run creates the shared unsupervised feature cache; subsequent classification, regression, and SHAP tasks reuse it.
    shared_features = get_or_create_shared_feature_bundle(project_data)

    result = train_fixed_classification(
        shared_features=shared_features,
        y_class=project_data.y_class,
        ordered_sample_ids=project_data.ordered_sample_ids,
        metadata=project_data.metadata,
    )
    artifact_path = save_classification_artifact(
        result=result,
        shared_features=shared_features,
        path=CLASSIFICATION_ARTIFACT_PATH,
    )

    header = "\n".join(
        [
            "CLASSIFICATION TASK: REALFORMER RISK-SUBTYPE CLASSIFICATION",
            f"Input scenario: {INPUT_SCENARIO} ({project_data.scenario_name})",
            f"Fixed split seed: {FIXED_CLASSIFICATION_SPLIT_SEED}",
            "Shared unsupervised feature processing is cached and reused by all tasks.",
            "",
        ]
    )
    CLASSIFICATION_METRICS_TXT.write_text(header, encoding="utf-8")
    append_text_and_flush(
        CLASSIFICATION_METRICS_TXT,
        format_classification_test_metrics(
            scenario_name=project_data.scenario_name,
            selected_seed=int(result["selected_seed"]),
            split=result["split"],
            test_metrics=result["test_metrics"],
        ),
    )
    append_text_and_flush(
        CLASSIFICATION_METRICS_TXT,
        f"Classification model artifact saved to: {Path(artifact_path)}",
    )

    print("Classification task completed.")
    print(f"Test metrics: {CLASSIFICATION_METRICS_TXT}")
    print(f"Classification model: {artifact_path}")


if __name__ == "__main__":
    main()
