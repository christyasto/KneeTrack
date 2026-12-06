"""Validate actual v2 profile values, labels, lineage and feature exports."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from generate_v2 import ROOT,FEATURE_NAMES,read,sha,dump,feature_vector,simulate_session


def require(test,message):
    if not test:raise AssertionError(message)


def csv_read(path):
    with Path(path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def validate(batch,replay=False):
    c=read(ROOT/'config.json');m=read(batch/'manifest.json');template=read(ROOT/'prepared/templates.json')
    keys={r['key']:r for r in template['records']}
    with np.load(ROOT/'prepared/templates.npz',allow_pickle=False) as d:arrays={k:d[k] for k in d.files}
    for field,path in [('config_sha256',ROOT/'config.json'),('generator_sha256',ROOT/'generate_v2.py'),
                       ('forward_model_sha256',ROOT/'prepared/forward_model.json'),('noise_calibration_sha256',ROOT/'prepared/noise_calibration.json'),
                       ('template_metadata_sha256',ROOT/'prepared/templates.json'),('features_sha256',batch/'features.csv'),
                       ('repetitions_sha256',batch/'repetitions.csv')]:
        require(sha(path)==m[field],'Checksum mismatch: '+field)
    require(sha(ROOT/'prepared/templates.npz')==template['template_arrays_sha256'],'Template array checksum')
    reps=csv_read(batch/'repetitions.csv');features=csv_read(batch/'features.csv')
    feature_map={(r['session_id'],r['rep_id']):r for r in features}
    rep_map={(r['session_id'],r['rep_id']):r for r in reps}
    require(len(rep_map)==len(reps) and len(feature_map)==len(features),'Duplicate repetition keys')
    require(set(rep_map)==set(feature_map),'Feature/annotation key mismatch')
    seen=set();allrows=0;affected_counts=Counter();min_r=float('inf');max_r=0.;outside=[];residual_checks=[]
    for session in m['sessions']:
        pid=session['session_id'];require(pid not in seen,'Duplicate ID');seen.add(pid)
        require(session['category']==m['category'],'Wrong session category')
        require(session['donor_person_id'] in c['train_people'],'Held-out donor used')
        file=batch/session['profile_file'];require(sha(file)==session['profile_sha256'],'Profile checksum')
        rows=csv_read(file);allrows+=len(rows)
        require(len(rows)==session['rows'],'Profile row count')
        grouped={}
        for r in rows:
            require(r['session_id']==pid and r['is_synthetic']=='1','Wrong row identity')
            grouped.setdefault(r['rep_id'],[]).append(r)
        require(len(grouped)==session['repetitions'],'Rep count')
        require(len(grouped)==sum(r['session_id']==pid for r in reps),'Orphan rep metadata')
        for rep_id,rr in grouped.items():
            meta=rep_map[(pid,rep_id)];source=keys[meta['template_key']];a=arrays[meta['template_key']]
            require(source['person_id']==session['donor_person_id'] and source['source_session_id']==session['source_session_id'],'Wrong template lineage')
            t=np.array([float(r['t_rep_s']) for r in rr]);q=np.array([float(r['simulated_angle_deg']) for r in rr])
            x=np.array([[float(r[k]) for k in ['lateral_ohms','central_ohms','medial_ohms']] for r in rr])
            require(np.isfinite(x).all() and np.all(x>0) and np.isfinite(q).all(),'Invalid numeric values')
            require(t[0]==0 and np.all(np.diff(t)>0),'Non-increasing rep times')
            require(np.max(np.diff(t))<=.01000001,'Unexpected time step')
            require(abs(t[-1]-float(meta['duration_s']))<1e-7,'Duration mismatch')
            side=source['side'];eligible=source['exercise'] in c['severity_exercises']
            affected=(eligible and session['category']!='baseline' and session['affected_side'] in [side,'bilateral'])
            label=(session['category'] if affected else 'baseline') if eligible else 'not_modelled'
            require(all(int(r['severity_eligible'])==int(eligible) for r in rr),'Severity eligibility mismatch')
            require(all(r['exercise']==source['exercise'] and r['side']==side for r in rr),'Exercise/side mismatch')
            require(int(meta['severity_eligible'])==int(eligible),'Metadata eligibility mismatch')
            require(all(r['movement_label']==label and int(r['affected'])==int(affected) for r in rr),'Affected-side label mismatch')
            require(all(r['scenario_label']==session['category'] for r in rr),'Scenario label mismatch')
            require(meta['movement_label']==label and int(meta['affected'])==int(affected),'Metadata label mismatch')
            ratio=float(meta['retained_excursion'])
            lo,hi=c['retained_excursion'][session['category']] if affected else (1.,1.)
            require(lo-1e-10<=ratio<=hi+1e-10,'Excursion parameter outside declared range')
            expected_rom=ratio*np.ptp(a[:,1]);actual_rom=np.ptp(q)
            # Sampling may miss an extrema knot, but discrepancy must remain very small.
            require(abs(actual_rom-expected_rom)<=max(.15,.003*expected_rom),'Angle excursion is inconsistent with scenario')
            require(q.min()>=a[:,1].min()-1e-7 and q.max()<=a[:,1].max()+1e-7,'Angle outside donor range')
            require(abs(actual_rom-float(meta['simulated_rom_deg']))<1e-6,'ROM annotation mismatch')
            expected_duration=a[-1,0]*float(meta['duration_multiplier'])+float(meta['extra_dwell_s'])
            require(abs(t[-1]-expected_duration)<1e-7,'Warp duration mismatch')
            computed=feature_vector(t,x,np.array(source['r0']));saved=feature_map[(pid,rep_id)]
            for key in FEATURE_NAMES:
                require(np.isclose(computed[key],float(saved[key]),rtol=1e-5,atol=1e-6),'Feature does not match raw profile: '+key)
            require(saved['movement_label']==label and saved['split']=='train','Feature identity/role')
            require(saved['exercise']==source['exercise'] and int(saved['severity_eligible'])==int(eligible),'Feature task eligibility')
            if not eligible:require(ratio==1 and float(meta['extra_dwell_s'])==0,'Unsupported sit-to-stand severity')
            min_r=min(min_r,float(x.min()));max_r=max(max_r,float(x.max()))
            outside.append(float(meta['forward_feature_outside_training_fraction']));affected_counts[label]+=1
        if replay:
            _,expected,_,_=simulate_session(session['category'],session['number'],c,template['records'],arrays,
                read(ROOT/'prepared/forward_model.json'),read(ROOT/'prepared/noise_calibration.json'))
            require(len(expected)==len(rows),'Replay row count')
            for original,new in zip(rows,expected):
                for field in ['t_rep_s','simulated_angle_deg','lateral_ohms','central_ohms','medial_ohms']:
                    require(float(original[field])==float(new[field]),'Deterministic replay failed')
            residual_checks.append(pid)
    require(len(seen)==m['count'],'Participant count')
    report={'status':'PASS','category':m['category'],'sessions':len(seen),'profile_rows':allrows,'repetitions':len(reps),
        'movement_labels':dict(affected_counts),'minimum_resistance_ohms':min_r,'maximum_resistance_ohms':max_r,
        'mean_forward_feature_outside_training_fraction':float(np.mean(outside)),
        'max_forward_feature_outside_training_fraction':float(np.max(outside)),
        'deterministic_replay_sessions':residual_checks,
        'checks':['Checksums','Training donor isolation','Category/side-aware labels','Finite positive resistance',
            'Strict within-repetition clocks','Excursion/duration equations','Donor angle bounds','Recomputed features'],
        'limits':['QA is not clinical validation.','Imported donor residuals are an assumption under modified motion.',
                  'Per-repetition format omits IMU quaternion/acceleration and whole-session transitions.']}
    dump(batch/'validation_report.json',report)
    print({k:v for k,v in report.items() if k not in ['checks','limits','deterministic_replay_sessions']})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--replay',action='store_true')
    args=p.parse_args();validate(args.batch.resolve(),args.replay)
