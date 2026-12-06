"""Assemble two explicit ML tasks and check the unpaired donor design (v2.3)."""
import csv
from collections import Counter
import numpy as np
from generate_v2 import ROOT,FEATURE_NAMES,read,sha,dump,write_csv,PREFIX

def rows(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def main():
    c=read(ROOT/'config.json');sessions=[];features=[];reps=[];checks=[]
    for category,count in c['counts'].items():
        assert count%10==0
        for batch in range(1,count//10+1):
            directory=ROOT/f'{category}_batch_{batch:03d}'
            m=read(directory/'manifest.json');v=read(directory/'validation_report.json')
            assert v['status']=='PASS' and m['category']==category and m['count']==10
            for field,path in [('config_sha256',ROOT/'config.json'),('generator_sha256',ROOT/'generate_v2.py'),('forward_model_sha256',ROOT/'prepared/forward_model.json'),('noise_calibration_sha256',ROOT/'prepared/noise_calibration.json'),('template_metadata_sha256',ROOT/'prepared/templates.json'),('features_sha256',directory/'features.csv'),('repetitions_sha256',directory/'repetitions.csv')]:
                assert m[field]==sha(path),(directory,field)
            for s in m['sessions']:
                assert sha(directory/s['profile_file'])==s['profile_sha256']
                sessions.append({'session_id':s['session_id'],'family_id':s['family_id'],'scenario_label':category,
                    'donor_person_id':s['donor_person_id'],'source_session_id':s['source_session_id'],
                    'affected_side':s['affected_side'],'profile_file':directory.name+'/'+s['profile_file'],
                    'profile_sha256':s['profile_sha256'],'repetitions':s['repetitions'],'profile_rows':s['rows'],'split':'train','is_synthetic':1})
            features.extend(rows(directory/'features.csv'));reps.extend(rows(directory/'repetitions.csv'))
            checks.append({'batch':directory.name,**v})
    total=sum(c['counts'].values())
    assert len(sessions)==len({s['session_id'] for s in sessions})==total
    assert len({s['profile_sha256'] for s in sessions})==total
    assert Counter(s['scenario_label'] for s in sessions)==Counter(c['counts'])
    assert set(s['donor_person_id'] for s in sessions)<=set(c['train_people'])
    for category,count in c['counts'].items():
        assert [s['session_id'] for s in sessions if s['scenario_label']==category]==[PREFIX[category]+f'{i:04d}' for i in range(1,count+1)]
    assert len({(r['session_id'],r['rep_id']) for r in features})==len(features)
    # v2.3 donor design: for each session number the three classes use three different donors,
    # and every class is balanced over the training donors (max-min <= 1 session).
    by_number={}
    for x in sessions:by_number.setdefault(int(x['session_id'][-4:]),{})[x['scenario_label']]=x
    distinct=0
    for number,group in by_number.items():
        donors=[group[k]['donor_person_id'] for k in group]
        assert len(set(donors))==len(donors),('Same donor reused across classes',number,donors)
        sources=[group[k]['source_session_id'] for k in group]
        assert len(set(sources))==len(sources),('Same source session reused across classes',number)
        distinct+=1
    balance={}
    for category in c['counts']:
        n=Counter(x['donor_person_id'] for x in sessions if x['scenario_label']==category)
        assert set(n)==set(c['train_people']) and max(n.values())-min(n.values())<=1,(category,n)
        balance[category]=dict(sorted(n.items()))
    assert len({x['family_id'] for x in sessions})==total,'Family IDs must be unique per session in v2.3'
    # No exact feature-vector copies across sessions.
    vectors=Counter(tuple(r[k] for k in FEATURE_NAMES) for r in features)
    duplicates=sum(v-1 for v in vectors.values() if v>1)
    # Descriptive class means for affected eligible movements (not a per-family ordering check).
    rom={}
    for exercise in c['severity_exercises']:
        rom[exercise]={}
        for label in ['baseline','moderate','severe']:
            vals=[float(r['simulated_rom_deg'])/float(r['source_rom_deg']) for r in reps if r['exercise']==exercise and r['movement_label']==label]
            rom[exercise][label]=float(np.mean(vals))
        assert rom[exercise]['severe']<rom[exercise]['moderate']<rom[exercise]['baseline'],rom
    # Kept for interface compatibility: with unique family IDs per session this removes nothing.
    unique=[];seen=set()
    for r in features:
        key=(r['family_id'],r['rep_id'],r['movement_label'])
        if key not in seen:unique.append(r);seen.add(key)
    assert len(unique)==len(features),'Unexpected duplicate (family, rep, label) keys'
    baseline=[r for r in features if r['scenario_label']=='baseline']
    severity=[r for r in unique if r['severity_eligible']=='1']
    assert set(r['exercise'] for r in baseline)==set(c['exercises'])
    assert set(r['movement_label'] for r in severity)=={'baseline','moderate','severe'}
    assert all(r['exercise'] in c['severity_exercises'] for r in severity)
    combined=ROOT/'combined';combined.mkdir(exist_ok=True)
    for name,data in [('sessions',sessions),('features_all',features),('repetitions_all',reps),('exercise_baseline_features',baseline),('exercise_all_scenarios_unique_features',unique),('severity_features',severity)]:write_csv(combined/(name+'.csv'),data)
    for exercise in c['severity_exercises']:write_csv(combined/f'severity_{exercise}_features.csv',[r for r in severity if r['exercise']==exercise])
    counts={}
    for category in c['counts']:
        rr=[r for r in reps if r['scenario_label']==category];ss=[s for s in sessions if s['scenario_label']==category]
        counts[category]={'sessions':len(ss),'repetitions':len(rr),'profile_rows':sum(s['profile_rows'] for s in ss),
            'exercises':dict(Counter(r['exercise'] for r in rr)),'movement_labels':dict(Counter(r['movement_label'] for r in rr)),
            'mean_forward_feature_outside_training_fraction':float(np.mean([float(r['forward_feature_outside_training_fraction']) for r in rr]))}
    report={'status':'PASS','version':c['version'],'counts':counts,'unique_sessions':total,
        'session_design':'unpaired','session_numbers_with_three_distinct_donors':distinct,
        'donor_sessions_per_class':balance,'exact_duplicate_feature_vectors':duplicates,
        'mean_retained_rom_fraction_by_label':rom,
        'exercise_baseline_rows':len(baseline),'exercise_all_scenarios_unique_rows':len(unique),'severity_rows':len(severity),
        'severity_class_counts':dict(Counter(r['movement_label'] for r in severity)),
        'feature_names':FEATURE_NAMES,'all_training_only':True,'batches':checks,
        'limitations':['All synthetic sessions descend from six real donors; split by donor, never by random row.',
            'Sit-to-stand severity is explicitly not_modelled.',
            'Severity labels describe simulation settings, not clinical grades.']}
    dump(combined/'validation_summary.json',report)
    print({k:v for k,v in report.items() if k not in ['batches','feature_names']})

if __name__=='__main__':main()
