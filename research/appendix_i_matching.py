"""Reproduce the exploratory Appendix I table from the saved primary audit."""
from pathlib import Path

import numpy as np
import pandas as pd

results = Path(__file__).resolve().parent / "results"
pairs = pd.read_csv(results / "audit_neighbours.csv").query("radius_id == 1").copy()
sources = pd.read_csv(results / "audit_sources.csv").query("radius_id == 1")
keys = ["label", "row_id"]
if pairs.duplicated(keys + ["neighbour"]).any() or sources.duplicated(keys).any():
    raise ValueError("Duplicate primary record")

original = sources[sources.paired_eligible].set_index(keys).paired_difference.sort_index()
group = pairs.groupby(keys)
medians = group[["independent_l1", "observed_l1"]].median()
reconstructed = medians.independent_l1 - medians.observed_l1
if not (group.size().eq(5).all() and reconstructed.index.equals(original.index)
        and np.allclose(reconstructed, original)):
    raise ValueError("Neighbour records disagree with the five-pair source summaries")

allowance = np.maximum(0.01, 0.05 * pairs.observed_distance)
error = (pairs.independent_distance - pairs.observed_distance).abs()
rows = []
for minimum, fractions in [(5, [1.0, 0.8, 0.5, 0.2]), (3, [0.8, 0.5, 0.2])]:
    for fraction in fractions:
        groups = pairs[error <= fraction * allowance].groupby(keys)
        differences = groups.independent_l1.median() - groups.observed_l1.median()
        eligible = differences[groups.size() >= minimum]
        for label, name in [(0, "legitimate"), (1, "fraud")]:
            values = eligible[eligible.index.get_level_values("label") == label]
            rows.append({
                "allowance_fraction": fraction, "minimum_pairs": minimum,
                "class": name, "eligible_applications": len(values),
                "sampled_applications": int((sources.label == label).sum()),
                "mean_contrast": values.mean(),
                "original_mean_same_applications": original.reindex(values.index).mean(),
            })
table = pd.DataFrame(rows)
table.to_csv(results / "appendix_i_matching.csv", index=False)
print(table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
