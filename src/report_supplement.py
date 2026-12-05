import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def results():
    d=json.loads((ROOT/'reports/deep_validation.json').read_text())
    m=json.loads((ROOT/'reports/model_results.json').read_text())
    a=d['edge_coordinate_audit']
    p=json.loads((ROOT/'reports/edge_pluto_audit.json').read_text())
    alt=p['centroid_reassignment_did']
    t=d['interactions']['terms']
    rows=[[label,f"{r['pct']:.2f}%",f"{r['ci_pct'][0]:.2f}% to {r['ci_pct'][1]:.2f}%",f"{r['p']:.3f}",f"{r['n']:,}"] for label,r in [(f"Minimum USD {int(k):,}",v) for k,v in d['threshold_did'].items()]+[(k.replace('_',' '),v) for k,v in d['exclusions'].items()]]
    model_rows=[[name,f"{m[name]['cv'][0]['rmse_mean']:.3f}",f"{m[name]['test_2024']['rmse']:.3f}",f"{m[name]['test_2024']['r2']:.3f}"] for name in ('linear','random_forest','xgboost')]
    paragraphs=[
    "The official ACRIS master record (document 2023051200360002, CRFN 2023000120128) confirms a $250 million DEED dated May 11, 2023. Its legal record matches Manhattan block 224, lot 1304, 450 Washington Street, unit COOP. The deed image and allocation across individual dwellings remain unverified. The record is not a confirmed ordinary apartment sale.",
    f"The refitted DiD range across thresholds is {min(x['pct'] for x in d['threshold_did'].values()):.2f}% to {max(x['pct'] for x in d['threshold_did'].values()):.2f}%; excluding both the $250m record and candidate packages gives {d['exclusions']['exclude_both']['pct']:.2f}%. This supports the $10,000 screen as a pragmatic nominal-transfer exclusion, not proof of causal identification.",
    f"Joint OLS on {d['interactions']['n']:,} complete records includes tenure interactions with age, construction era and neighborhood plus quarter effects (R² = {d['interactions']['r2']:.3f}). Age and era are correlated; coefficients describe conditional associations, not causal effects.",
    f"Coordinate audit: {a['outside']:,} of {a['n']:,} buffered transactions are outside the polygon; median distance {a['distance_m_quantiles']['0.5']:.1f} m, maximum {a['distance_m_quantiles']['1.0']:.1f} m. There are {a['unique_addresses']:,} distinct recorded addresses and {a['same_address_multiple_coordinates']} addresses with multiple coordinate pairs. MapPLUTO parcel centroids match {p['matched_transactions']:,} records, of which {p['inside_using_pluto_centroid']:,} fall inside. Reassigning these records gives {alt['pct']:.2f}% (95% CI {alt['ci_pct'][0]:.2f}% to {alt['ci_pct'][1]:.2f}%, p = {alt['p']:.3f}). Parcel centroids are not verified street entrances; the polygon baseline is retained.",
    f"The three price models were retrained with corrected inputs using the original expanding-window CV and 2024 holdout. The CV-selected model is {m['best_model']}; prediction metrics are not causal estimates."]
    return paragraphs,rows,model_rows,[[x['term'],f"{x['coef']:.3f}",f"{x['se']:.3f}",f"{x['p']:.3f}"] for x in t]
def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]+["| "+" | ".join(r)+" |" for r in rows])
def markdown():
    p,r,m,t=results()
    return "\n\n".join([p[0],p[1],"![Refitted sensitivity](../figures/validation/deep_sensitivity.png)","*Figure 17. Refitted DiD and clustered intervals.*",table(["Specification","Estimate","95% CI","p","N"],r),p[2],table(["Interaction","Coefficient","SE","p"],t),p[3],p[4],table(["Model","CV RMSE","2024 RMSE","2024 R²"],m)])
