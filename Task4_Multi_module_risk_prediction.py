from __future__ import annotations

from Task2_Features_input_matrix_common import (
    FIXED_REGRESSION_SPLIT_SEEDS,
    INPUT_SCENARIO,
    OUTPUT_DIR,
    append_text_and_flush,
    format_regression_target_test_metrics,
    get_or_create_shared_feature_bundle,
    load_project_data,
    save_regression_artifact,
    save_regression_manifest,
    train_fixed_single_target_regression,
)


REGRESSION_METRICS_TXT = OUTPUT_DIR / (
    f"regression_test_metrics_scenario_{INPUT_SCENARIO}.txt"
)


def main() -> None:
    project_data = load_project_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Reuse the same molecular representations as the classification task; create the cache automatically when it does not exist.
    shared_features = get_or_create_shared_feature_bundle(project_data)
    target_names = [str(name) for name in project_data.tables["regression_cols"]]

    header = "\n".join(
        [
            "REGRESSION TASK: INDEPENDENT SINGLE-TARGET RESNET PREDICTION",
            f"Input scenario: {INPUT_SCENARIO} ({project_data.scenario_name})",
            "Each target uses its preselected fixed split seed.",
            "Fixed split seeds: "
            + "; ".join(
                f"{name}={FIXED_REGRESSION_SPLIT_SEEDS[name]}" for name in target_names
            ),
            "Shared unsupervised feature processing is cached and reused by all tasks.",
            "",
        ]
    )
    REGRESSION_METRICS_TXT.write_text(header, encoding="utf-8")

    for target_index, target_name in enumerate(target_names):
        result = train_fixed_single_target_regression(
            x_flat=shared_features.x_flat,
            y_target=project_data.y_reg[:, target_index],
            target_name=target_name,
            target_index=target_index,
            ordered_sample_ids=project_data.ordered_sample_ids,
            metadata=project_data.metadata,
        )
        artifact_path = save_regression_artifact(
            result=result,
            input_dim=shared_features.x_flat.shape[1],
        )
        append_text_and_flush(
            REGRESSION_METRICS_TXT,
            format_regression_target_test_metrics(
                scenario_name=project_data.scenario_name,
                target_name=target_name,
                selected_seed=int(result["selected_seed"]),
                split=result["split"],
                test_metrics=result["test_metrics"],
            ),
        )
        append_text_and_flush(
            REGRESSION_METRICS_TXT,
            f"Regression model artifact saved | target = {target_name}: {artifact_path}",
        )
        print(f"Regression target completed: {target_name}")

    manifest_path = save_regression_manifest(target_names)
    append_text_and_flush(
        REGRESSION_METRICS_TXT,
        f"Regression artifact manifest saved to: {manifest_path}",
    )
    print("All regression prediction tasks completed.")
    print(f"Test metrics: {REGRESSION_METRICS_TXT}")
    print(f"Model manifest: {manifest_path}")


if __name__ == "__main__":
    main()
