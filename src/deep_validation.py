"""Reproducible additional housing checks, using the corrected data pipeline."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from src import clean, ingest, zone, features, event_study as es
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports'/'deep_validation.json'
FIG=ROOT/'reports'/'figures'/'validation'/'deep_sensitivity.png'

def sample_at_threshold(raw, pluto, units, billing, polygon, threshold):
    s,_=clean.keep_market_sales(raw,min_price=threshold)
    for fun in (clean.keep_residential,clean.collapse_package_deals,clean.flag_low_prices,clean.parse_units):
        s,_=fun(s)
    s,_=clean.attach_pluto(s,pluto,units,billing)
    s,_=clean.correct_numeric_fields(s)
    s,_=zone.assign_groups(s,polygon)
    return es.policy_sample(features.add_features(s))

def run():
    raw,pluto,units,billing=[pd.read_parquet(p) for p in (ingest.SALES_PATH,ingest.PLUTO_PATH,ingest.CONDO_UNITS_PATH,ingest.CONDO_BILLING_PATH)]
    polygon=zone.load_zone_polygon()
    checks={}
    for t in (0,1000,10000,100000):
        frame=sample_at_threshold(raw,pluto,units,billing,polygon,t)
        checks[str(t)]=es.diff_in_diff(frame)
    sales=features.add_features(pd.read_parquet(zone.ZONED_PATH))
    baseline=es.policy_sample(sales)
    exclusions={}
    for label,mask in [('exclude_250m',baseline.sale_price<250_000_000),('exclude_packages',baseline.n_in_deal==1),
                       ('exclude_both',(baseline.sale_price<250_000_000)&(baseline.n_in_deal==1))]:
        exclusions[label]=es.diff_in_diff(baseline.loc[mask])
    # Tenure-specific age slopes and tenure x era plus neighborhood controls.
    # Age is continuous within era; age and era are related, not independent causes.
    f=baseline.dropna(subset=['building_age','year_built','neighborhood']).copy()
    f['age10']=f.building_age/10
    f['era']=pd.cut(f.year_built,[1799,1945,1980,2000,2100],labels=['pre1946','1946–1980','1981–2000','2001+']).astype(str)
    fit=smf.ols('log_price ~ C(tenure)*age10 + C(tenure)*C(era) + C(tenure)*C(neighborhood) + C(quarter)',data=f).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(f.neighborhood)[0]})
    names=[n for n in fit.params.index if ':' in n and ('age10' in n or 'era' in n)]
    interactions=[{'term':n,'coef':float(fit.params[n]),'se':float(fit.bse[n]),'p':float(fit.pvalues[n])} for n in names]
    edge=sales.loc[(sales.group!='zone')&(sales.group_buffered=='zone')].copy()
    d=zone.boundary_distance_m(edge.longitude,edge.latitude,polygon)
    geo={'n':len(edge),'outside':int((d>0).sum()),'distance_m_quantiles':{str(k):float(v) for k,v in d.quantile([0,.25,.5,.75,1]).items()},
         'unique_addresses':int(edge.address.nunique()),'coordinate_missing':int(edge[['latitude','longitude']].isna().any(axis=1).sum()),
         'same_address_multiple_coordinates':int((edge.groupby('address').apply(lambda g:len(g[['latitude','longitude']].drop_duplicates()),include_groups=False)>1).sum())}
    out={'threshold_did':checks,'exclusions':exclusions,'interactions':{'n':int(fit.nobs),'r2':float(fit.rsquared),'terms':interactions},'edge_coordinate_audit':geo}
    OUT.write_text(json.dumps(out,indent=2))
    points=list(checks.items())+list(exclusions.items())
    fig,ax=plt.subplots(figsize=(8,4.8))
    y=np.arange(len(points)); v=np.array([r['pct'] for _,r in points])
    lo=np.array([r['ci_pct'][0] for _,r in points]); hi=np.array([r['ci_pct'][1] for _,r in points])
    ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',color='#365b82');ax.axvline(0,color='gray',ls='--')
    ax.set_yticks(y,[('$'+k+' minimum' if k.isdigit() else k.replace('_',' ')) for k,_ in points]);ax.invert_yaxis();ax.set_xlabel('Relative price change (%) with clustered 95% CI');fig.tight_layout();fig.savefig(FIG,dpi=180);plt.close(fig)
    return out
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
