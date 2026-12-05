"""Compare sale coordinates to publicly available MapPLUTO parcel centroids."""
import json
import pandas as pd
import requests
from src import zone, features, event_study as es

def run():
    s=pd.read_parquet(zone.ZONED_PATH)
    e=s[(s.group!='zone')&(s.group_buffered=='zone')].copy()
    keys=sorted(e.building_bbl.dropna().unique())
    r=requests.get('https://data.cityofnewyork.us/resource/64uk-42ks.json',params={'$select':'bbl,latitude,longitude','$where':'bbl in ('+','.join("'"+k+"'" for k in keys)+')','$limit':500},timeout=45)
    r.raise_for_status()
    d=pd.DataFrame(r.json())
    d['building_bbl']=d.bbl.astype(float).astype('int64').astype(str)
    d=d.rename(columns={'latitude':'pluto_lat','longitude':'pluto_lon'})
    for c in ['pluto_lat','pluto_lon']: d[c]=pd.to_numeric(d[c],errors='coerce')
    e=e.join(d.drop_duplicates('building_bbl').set_index('building_bbl')[['pluto_lat','pluto_lon']],on='building_bbl')
    inside=zone.in_zone(e.pluto_lon,e.pluto_lat,zone.load_zone_polygon())
    alt=s.copy()
    alt.loc[inside[inside.fillna(False)].index,'group']='zone'
    out={'source':'https://data.cityofnewyork.us/d/64uk-42ks','unique_requested_building_bbl':len(keys),'matched_transactions':int(inside.notna().sum()),'inside_using_pluto_centroid':int(inside.fillna(False).sum()),'outside_using_pluto_centroid':int((~inside).fillna(False).sum()),'unmatched':int(inside.isna().sum()),'centroid_reassignment_did':es.diff_in_diff(es.policy_sample(features.add_features(alt))),'interpretation':'MapPLUTO parcel centroids cross-check sale coordinates, not independent street-address geocoding; unmatched records retain the original assignment.'}
    (zone.PROJECT_DIR/'reports/edge_pluto_audit.json').write_text(json.dumps(out,indent=2))
    return out
if __name__=='__main__': print(run())
