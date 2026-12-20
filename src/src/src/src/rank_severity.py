import numpy as np
import pandas as pd

def rank_and_aggregate(patch_ids, composite_scores, metadata_dict, top_k=50):
    df = pd.DataFrame({
        'patch_id': patch_ids,
        'composite_anomaly_score': composite_scores
    })
    sorted_df = df.sort_values(by='composite_anomaly_score', ascending=False)
    top_anomalies = sorted_df.head(top_k)
    return top_anomalies
