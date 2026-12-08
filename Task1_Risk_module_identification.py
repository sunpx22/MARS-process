from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from Task2_Features_input_matrix_common import INPUT_SCENARIO, OUTPUT_DIR, load_project_data


N_CLUSTERS, RANDOM_STATE = 3, 179
METHODS = ("GMM", "KMeans", "Agglomerative")
RISK_LEVELS = ("Low-risk", "Medium-risk", "High-risk")

MODULES = [
    ("Model 1", "Environmental Fate Module", "Environmental Fate Indexes", "tied", "k-means++", "average"),
    ("Model 2", "Aquatic Toxicity Module", "Aquatic Hazard Indexes", "tied", "k-means++", "complete"),
    ("Model 3", "ADMET Module", "Pharmacokinetic and Toxicity-related Endpoint Indexes (PEIs)", "full", "random", "complete"),
    ("Model 4", "CNS Exposure Module", "Blood-Brain Barrier (D Indexes)", "tied", "k-means++", "complete"),
    ("Model 5", "Metabolism Disruption Module", "CYP 3A4 Inhibitor (M Indexes)", "tied", "random", "complete"),
    ("Model 6", "Endocrine Disruption Module", "NR pathway-related indicators", "full", "k-means++", "complete"),
    ("Model 7", "Stress Response Module", "SR pathway-related indicators", "tied", "k-means++", "average"),
]


def fit_cluster(X, method, settings):
    if method == "GMM":
        model = GaussianMixture(
            n_components=N_CLUSTERS, covariance_type=settings[0], n_init=10,
            max_iter=1000, reg_covar=1e-6, random_state=RANDOM_STATE
        )
    elif method == "KMeans":
        model = KMeans(
            n_clusters=N_CLUSTERS, init=settings[1], n_init=20,
            max_iter=1000, random_state=RANDOM_STATE
        )
    else:
        model = AgglomerativeClustering(
            n_clusters=N_CLUSTERS, linkage=settings[2]
        )
    return model.fit_predict(X)


def main():
    project_data = load_project_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target_names = [str(name) for name in project_data.tables["regression_cols"]]
    assignments = project_data.metadata.reset_index()[["Sample_ID", "Abberivations"]].copy()
    metrics, profiles = [], []

    for model_id, module, target, *settings in MODULES:
        if target not in target_names:
            raise ValueError(f"Missing regression target: {target}")
        values = np.asarray(project_data.y_reg[:, target_names.index(target)], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values found in {target}.")
        X = StandardScaler().fit_transform(values.reshape(-1, 1))

        for method in METHODS:
            labels = fit_cluster(X, method, settings)
            clusters = np.unique(labels)
            score = silhouette_score(X, labels) if 2 <= len(clusters) < len(labels) else np.nan
            ordered = sorted(clusters, key=lambda c: values[labels == c].mean())
            risk_map = dict(zip(ordered, RISK_LEVELS))
            prefix = f"{model_id.replace(' ', '')}_{method}"
            assignments[f"{prefix}_Cluster"] = labels
            assignments[f"{prefix}_Risk"] = [risk_map[label] for label in labels]
            metrics.append({
                "Model_ID": model_id, "Risk_Module": module,
                "Method": method, "Silhouette_Coefficient": score
            })

            profiles.extend([
                {
                    "Model_ID": model_id, "Risk_Module": module, "Method": method,
                    "Cluster_ID": int(cluster), "Risk_Level": risk_map[cluster],
                    "n": int(np.sum(labels == cluster)),
                    "Percentage": float(np.mean(labels == cluster) * 100),
                    "Mean": float(values[labels == cluster].mean()),
                    "SD": float(values[labels == cluster].std(ddof=1)),
                    "Median": float(np.median(values[labels == cluster])),
                    "Minimum": float(values[labels == cluster].min()),
                    "Maximum": float(values[labels == cluster].max())
                }
                for cluster in ordered
            ])

    output_file = OUTPUT_DIR / f"Task1_Risk_module_identification_scenario_{INPUT_SCENARIO}.xlsx"
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        assignments.to_excel(writer, sheet_name="Cluster_Assignments", index=False)
        pd.DataFrame(metrics).to_excel(writer, sheet_name="Silhouette", index=False)
        pd.DataFrame(profiles).to_excel(writer, sheet_name="Cluster_Profiles", index=False)
    print(f"Task 1 completed: {output_file}")


if __name__ == "__main__":
    main()
