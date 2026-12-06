"""NumPy-only functional scenario simulator (v2.3, unpaired sessions). No clinical severity claims.

v2.3 change: every (category, number) session has its own random stream, and for the same
session number the baseline, moderate and severe sessions use three different donors. Each
class stays balanced over the six training donors, so donor identity does not predict class.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
V1=ROOT.parent/'Synthetic_Observed_v1'
CLASSES=['baseline','moderate','severe']
PREFIX={'baseline':'V23B','moderate':'V23M','severe':'V23S'}
FEATURE_NAMES=[f'{c}_{s}' for c in ['lateral','central','medial']
               for s in ['std','p10','p90','range','mean_abs_slope','end_minus_start']]
FEATURE_NAMES+=['corr_lateral_central','corr_lateral_medial','corr_central_medial','duration_s']


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def seeded(config,number,stream=0):
    token=int.from_bytes(hashlib.sha256(config['version'].encode()).digest()[:4],'little')
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([config['master_seed'],number,stream,token])))


def smooth(values,n):
    kernel=np.hanning(n);kernel/=kernel.sum()
    return np.convolve(np.pad(values,(n//2,n//2),mode='edge'),kernel,mode='valid')


def forward_basis(t,theta,config):
    a=theta/100
    velocity=np.gradient(a,t)
    direction=np.tanh(velocity/.15)
    history=np.empty_like(a);history[0]=a[0]
    for i in range(1,len(a)):
        rate=1-np.exp(-(t[i]-t[i-1])/config['history_time_constant_s'])
        history[i]=history[i-1]+rate*(a[i]-history[i-1])
    phi=np.column_stack([a,a*a,a*a*a,direction,a*direction,a*a*direction,
                         velocity,abs(velocity),history,a-history])
    return phi-phi[0]


def fit_forward(records,arrays,config,people):
    models={}
    for exercise in config['exercises']:
        chosen=[r for r in records if r['exercise']==exercise and r['person_id'] in people]
        by_person=Counter(r['person_id'] for r in chosen)
        xs=[];ys=[];ws=[]
        for r in chosen:
            a=arrays[r['key']];t=a[:,0];theta=a[:,1];x=a[:,2:5]
            xs.append(forward_basis(t,theta,config))
            log=np.log(x/np.array(r['r0']));ys.append(log-log[0])
            ws.append(np.full(len(t),1/(len(people)*by_person[r['person_id']]*len(t))))
        x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws);w/=w.sum()
        scale=np.sqrt(np.sum(w[:,None]*x*x,axis=0));scale=np.maximum(scale,1e-6)
        z=x/scale
        coef=np.linalg.solve(z.T@(w[:,None]*z)+config['forward_ridge_alpha']*np.eye(z.shape[1]),z.T@(w[:,None]*y))
        models[exercise]={'scale':scale.tolist(),'coef':coef.tolist(),
                          'training_phi_min':x.min(axis=0).tolist(),'training_phi_max':x.max(axis=0).tolist(),
                          'training_people':sorted(people),'training_reps':len(chosen)}
    return models


def predict_delta(t,theta,model,config):
    return (forward_basis(t,theta,config)/np.array(model['scale']))@np.array(model['coef'])


def assess_forward(records,arrays,config,models):
    reports=[]
    # Six leave-one-training-donor-out checks plus two untouched-donor descriptive checks.
    for person in [f'P{i:02d}' for i in range(1,9)]:
        train=[p for p in config['train_people'] if p!=person]
        fitted=fit_forward(records,arrays,config,train) if person in config['train_people'] else models
        for exercise in config['exercises']:
            entries=[]
            for r in records:
                if r['person_id']!=person or r['exercise']!=exercise:continue
                a=arrays[r['key']];t=a[:,0];theta=a[:,1];x=a[:,2:5];r0=np.array(r['r0'])
                pred=x[0]*np.exp(predict_delta(t,theta,fitted[exercise],config))
                mae=np.mean(abs(pred-x)/r0*100,axis=0)
                base=np.mean(abs(x[0]-x)/r0*100,axis=0)
                entries.append((mae,base))
            reports.append({'held_out_person':person,'exercise':exercise,
                'forward_mae_percentage_points_R0':np.mean([a for a,b in entries],axis=0).tolist(),
                'constant_start_baseline_mae_percentage_points_R0':np.mean([b for a,b in entries],axis=0).tolist(),
                'repetitions':len(entries),'fit_people':train})
    summary={}
    for exercise in config['exercises']:
        selected=[r for r in reports if r['exercise']==exercise]
        fm=np.mean([r['forward_mae_percentage_points_R0'] for r in selected],axis=0)
        bm=np.mean([r['constant_start_baseline_mae_percentage_points_R0'] for r in selected],axis=0)
        summary[exercise]={'forward_mae_percentage_points_R0':fm.tolist(),
                           'constant_baseline_mae_percentage_points_R0':bm.tolist(),
                           'mean_relative_improvement':float(1-fm.mean()/bm.mean())}
    return {'method':'Held-out donor prediction of resistance change using known IMU angle and initial resistance; no donor residual correction in this assessment.',
            'summary':summary,'per_person':reports,
            'limitations':['Tests only observed baseline motion, not impaired movement.',
                           'Transporting a donor residual into altered motion is an additional unvalidated assumption.',
                           'These are forward sensor reconstruction errors, not classification accuracy.']}


def prepare():
    config=read(ROOT/'config.json');manifest=read(V1/'prepared/source_manifest.json')
    output=ROOT/'prepared';output.mkdir(exist_ok=True)
    records=[];arrays={};sourcehashes={}
    for s in manifest['sessions']:
        if not s['eligible']:continue
        sourcefile=V1/'prepared'/(s['id']+'.npz')
        if sha(sourcefile)!=s['cache_sha256']:raise ValueError('V1 cache changed: '+s['id'])
        sourcehashes[s['id']]=sha(sourcefile)
        with np.load(sourcefile,allow_pickle=False) as npz:
            for rep in s['reps']:
                if rep['exercise'] not in config['exercises']:continue
                side=rep['side'];t=npz[side+'_t'];q=npz[side+'_angle'];x=npz[side+'_x']
                mask=(t>=rep['start_s']-1e-8)&(t<=rep['end_s']+1e-8)
                if mask.sum()<10 or np.mean((q[mask]>=-20)&(q[mask]<=170))<.97:continue
                r0=np.median(x[t<=.5],axis=0)
                rt=t[mask]-t[mask][0];grid=np.linspace(0,rt[-1],config['phase_points'])
                angle=smooth(np.interp(grid,rt,q[mask]),config['smoothing_points'])
                if np.ptp(angle)<30:continue
                signals=np.column_stack([np.interp(grid,rt,x[mask,j]) for j in range(3)])
                key=f"{s['id']}_{side}_{rep['exercise']}_{rep['rep_id']}"
                arrays[key]=np.column_stack([grid,angle,signals])
                records.append({'key':key,'person_id':s['person_id'],'source_session_id':s['id'],
                    'exercise':rep['exercise'],'side':side,'source_rep_id':rep['rep_id'],'r0':r0.tolist(),
                    'duration_s':float(rt[-1]),'angle_min_deg':float(angle.min()),'angle_max_deg':float(angle.max())})
    np.savez_compressed(output/'templates.npz',**arrays)
    dump(output/'templates.json',{'records':records,'v1_manifest_sha256':sha(V1/'prepared/source_manifest.json'),
         'source_cache_hashes':sourcehashes,'config_sha256':sha(ROOT/'config.json'),
         'template_arrays_sha256':sha(output/'templates.npz')})
    real=[]
    for r in records:
        a=arrays[r['key']];t=np.round(np.linspace(0,a[-1,0],int(np.ceil(a[-1,0]*config['output_hz']))+1),8)
        x=np.round(np.column_stack([np.interp(t,a[:,0],a[:,j]) for j in range(2,5)]),4)
        split='train' if r['person_id'] in config['train_people'] else ('validation' if r['person_id']=='P07' else 'test')
        real.append({'donor_person_id':r['person_id'],'source_session_id':r['source_session_id'],'template_key':r['key'],'exercise':r['exercise'],'side':r['side'],'split':split,'is_synthetic':0,**feature_vector(t,x,np.array(r['r0']))})
    write_csv(output/'real_baseline_features.csv',real)
    models=fit_forward(records,arrays,config,config['train_people'])
    dump(output/'forward_model.json',models)
    assessment=assess_forward(records,arrays,config,models)
    dump(output/'forward_assessment.json',assessment)
    # Frozen noise calibration from six training donors, reused identically for all classes.
    noise=read(V1/'batch_001/calibration.json')
    if noise['train_people']!=config['train_people']:raise ValueError('Unexpected noise calibration donor pool')
    dump(output/'noise_calibration.json',noise)
    print(json.dumps({'template_repetitions':len(records),'forward_assessment':assessment['summary']},indent=2))


def transform_motion(a,exercise,retained,duration_multiplier,pause):
    if exercise=='sit_to_stand' and (retained!=1 or pause!=0):
        raise ValueError('Sit-to-stand severity is not modelled')
    phase=np.linspace(0,1,len(a));theta=a[:,1]
    anchor=float(theta.min() if exercise=='heel_slide' else theta.max())
    modified=anchor+retained*(theta-anchor)
    center=float(phase[np.argmax(theta) if exercise=='heel_slide' else np.argmin(theta)])
    cdf=1/(1+np.exp(-(phase-center)/.035));cdf=(cdf-cdf[0])/(cdf[-1]-cdf[0])
    duration=a[-1,0]*duration_multiplier
    times=duration*phase+pause*cdf
    return times,modified


def sensor_render(a,new_t,new_theta,model,r0,noise_profile,nuisance,config,rng):
    # Delta response plus donor residual: baseline zero-limitation delta is zero.
    original_response=predict_delta(a[:,0],a[:,1],model,config)
    modified_response=predict_delta(new_t,new_theta,model,config)
    change=modified_response-original_response
    if abs(change).max()>config['maximum_forward_log_change']:
        raise ValueError('Forward response exceeds fixed log-change QA bound; inspect model, do not silently clip/reseed')
    original_log=np.log(a[:,2:5]/r0)
    signal=original_log[0]+nuisance['baseline']+nuisance['gain']*(original_log-original_log[0]+change)
    u=new_t/new_t[-1]
    signal+=(3*u*u-2*u*u*u)[:,None]*nuisance['drift']
    n=int(np.ceil(new_t[-1]*config['output_hz']))+1
    # Uniform near-100-Hz grid includes both endpoints without a tiny final interval.
    # Canonical exported precision is applied before computing any slope features.
    t=np.round(np.linspace(0,new_t[-1],n),8)
    theta=np.interp(t,new_t,new_theta)
    logs=np.column_stack([np.interp(t,new_t,signal[:,j]) for j in range(3)])
    rho=float(noise_profile['noise_lag1']);sig=np.array(noise_profile['noise_sigma'])
    innovations=rng.standard_normal((len(t),3))@np.linalg.cholesky(np.array(noise_profile['noise_correlation'])).T
    eps=np.zeros_like(innovations);eps[0]=innovations[0]
    for i in range(1,len(eps)):eps[i]=rho*eps[i-1]+np.sqrt(1-rho*rho)*innovations[i]
    logs+=np.clip(eps,-3,3)*sig
    x=np.round(r0*np.exp(logs),4)
    if not np.isfinite(x).all() or (x<=0).any():raise ValueError('Invalid synthetic resistance')
    phi=forward_basis(new_t,new_theta,config)
    lo=np.array(model['training_phi_min']);hi=np.array(model['training_phi_max'])
    outside=np.any((phi<lo-1e-6)|(phi>hi+1e-6),axis=1)
    return t,theta,x,{'max_abs_forward_log_change':float(abs(change).max()),
        'forward_feature_outside_training_fraction':float(outside.mean())}


def feature_vector(t,x,r0):
    z=100*(x/r0-1);f=[]
    for j in range(3):
        v=z[:,j]
        f.extend([v.std(),np.percentile(v,10),np.percentile(v,90),np.ptp(v),
                  np.mean(abs(np.diff(v)/np.diff(t))),np.mean(v[-5:])-np.mean(v[:5])])
    for i,j in [(0,1),(0,2),(1,2)]:
        av=z[:,i]-z[:,i].mean();bv=z[:,j]-z[:,j].mean();den=np.linalg.norm(av)*np.linalg.norm(bv)
        f.append(float(av@bv/den) if den>1e-12 else 0.)
    f.append(t[-1]);return {k:round(float(v),9) for k,v in zip(FEATURE_NAMES,f)}


def category_stream(category,stream):
    # Separate random stream per class: no shared draws between scenario classes.
    return 1000*CLASSES.index(category)+stream


def person_parameters(config,category,number):
    rng=seeded(config,number,category_stream(category,0))
    people=seeded(config,0,0).permutation(config['train_people']).tolist()
    # Balanced round-robin per class, rotated by a fixed class offset. With six donors and
    # offset 2, the three classes use three different donors for the same session number.
    offset=config['donor_offset_per_class']*CLASSES.index(category)
    donor=people[(number-1+offset)%len(people)]
    affected=['L','R','bilateral'][int(rng.integers(3))]
    profile=float(rng.uniform())
    speed=float(rng.uniform(*config['baseline_speed_multiplier']))
    slow_control=bool(rng.uniform()<config['slow_baseline_probability'])
    nuisance={}
    for side in ['L','R']:
        nuisance[side]={'baseline':rng.uniform(-1,1,3)*config['nuisance_log_baseline_bound'],
                        'gain':1+rng.uniform(-1,1,3)*config['nuisance_log_response_gain_bound'],
                        'drift':rng.uniform(-1,1,3)*config['nuisance_log_drift_bound']}
    return rng,donor,affected,profile,speed,slow_control,nuisance


def simulate_session(category,number,config,records,arrays,models,noise,*,include_profiles=True,donor_override=None):
    rng,donor,affected,profile,speed,slow_control,nuisance=person_parameters(config,category,number)
    if donor_override is not None:donor=donor_override
    source_ids=sorted(set(r['source_session_id'] for r in records if r['person_id']==donor))
    source=source_ids[int(rng.integers(len(source_ids)))]
    chosen=[r for r in records if r['source_session_id']==source]
    rep_rng=seeded(config,number,category_stream(category,10))
    session=PREFIX[category]+f'{number:04d}'
    family=f'V23F{PREFIX[category][-1]}{number:04d}'  # one synthetic subject per session; no cross-class pairing
    retention_range=config['retained_excursion'][category]
    retention=retention_range[1]-profile*(retention_range[1]-retention_range[0])
    timing_range=config['limitation_duration_multiplier'][category]
    timing=timing_range[0]+profile*(timing_range[1]-timing_range[0])
    profiles=[];reps=[];features=[]
    for index,r in enumerate(chosen,1):
        side=r['side'];eligible=r['exercise'] in config['severity_exercises']
        active=eligible and category!='baseline' and affected in [side,'bilateral']
        # Draw the same set of controls for every repetition so stream use does not depend on labels.
        jitter=float(rep_rng.uniform(-config['per_rep_excursion_jitter'],config['per_rep_excursion_jitter']))
        duration_jitter=float(rep_rng.uniform(.95,1.05));pause_u=float(rep_rng.uniform())
        slow_duration=float(rep_rng.uniform(*config['slow_baseline_multiplier']))
        ratio=float(np.clip(retention+jitter,*retention_range)) if active else 1.
        pause_range=config['extra_dwell_s'][category]
        pause=float(pause_range[0]+pause_u*(pause_range[1]-pause_range[0])) if active else 0.
        timing_factor=speed*duration_jitter*(timing if active else 1.)
        if not active and slow_control:timing_factor=slow_duration*duration_jitter
        a=arrays[r['key']];new_t,new_theta=transform_motion(a,r['exercise'],ratio,timing_factor,pause)
        t,q,x,diagnostics=sensor_render(a,new_t,new_theta,models[r['exercise']],np.array(r['r0']),
            noise['profiles'][0 if side=='L' else 1],nuisance[side],config,seeded(config,number,category_stream(category,100+index)))
        rep_id=f'R{index:03d}';movement_label=(category if active else 'baseline') if eligible else 'not_modelled'
        meta={'session_id':session,'family_id':family,'scenario_label':category,
              'movement_label':movement_label,'severity_eligible':int(eligible),'affected':int(active),'donor_person_id':donor,
              'source_session_id':source,'template_key':r['key'],'rep_id':rep_id,'side':side,'exercise':r['exercise'],
              'retained_excursion':ratio,'duration_multiplier':timing_factor,'extra_dwell_s':pause,
              'source_rom_deg':float(np.ptp(a[:,1])),'source_duration_s':float(a[-1,0]),
              'simulated_rom_deg':float(np.ptp(q)),'duration_s':float(t[-1]),
              'simulated_min_deg':float(q.min()),'simulated_max_deg':float(q.max()),
              'lateral_R0':r['r0'][0],'central_R0':r['r0'][1],'medial_R0':r['r0'][2],
              **diagnostics,'split':'train','is_synthetic':1}
        reps.append(meta)
        feat={k:meta[k] for k in ['session_id','family_id','scenario_label','movement_label','severity_eligible','affected','donor_person_id','source_session_id','rep_id','side','exercise','split','is_synthetic']}
        feat.update(feature_vector(t,x,np.array(r['r0'])));features.append(feat)
        for i in range(len(t)) if include_profiles else []:
            profiles.append({'session_id':session,'rep_id':rep_id,'side':side,'exercise':r['exercise'],
                't_rep_s':round(float(t[i]),8),'simulated_angle_deg':round(float(q[i]),8),
                'lateral_ohms':float(x[i,0]),'central_ohms':float(x[i,1]),'medial_ohms':float(x[i,2]),
                'scenario_label':category,'movement_label':movement_label,'severity_eligible':int(eligible),'affected':int(active),'is_synthetic':1})
    return {'session_id':session,'family_id':family,'category':category,'number':number,
            'donor_person_id':donor,'source_session_id':source,'affected_side':affected if category!='baseline' else 'none',
            'slow_baseline_control':slow_control,'scenario_profile':profile,
            'nuisance_parameters':{s:{k:v.tolist() for k,v in n.items()} for s,n in nuisance.items()}},profiles,reps,features


def generate(category,start,count,out):
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing overwrite: '+str(out))
    config=read(ROOT/'config.json');templates=read(ROOT/'prepared/templates.json')
    if sha(ROOT/'config.json')!=templates['config_sha256']:raise ValueError('Configuration changed')
    if sha(ROOT/'prepared/templates.npz')!=templates['template_arrays_sha256']:raise ValueError('Templates changed')
    models=read(ROOT/'prepared/forward_model.json');noise=read(ROOT/'prepared/noise_calibration.json')
    with np.load(ROOT/'prepared/templates.npz',allow_pickle=False) as npz:arrays={k:npz[k] for k in npz.files}
    sessions=[];allfeatures=[];allreps=[]
    for number in range(start,start+count):
        meta,profiles,reps,features=simulate_session(category,number,config,templates['records'],arrays,models,noise)
        path=out/'profiles'/(meta['session_id']+'.csv');write_csv(path,profiles)
        meta.update({'profile_file':str(path.relative_to(out)).replace('\\','/'),'profile_sha256':sha(path),
                     'rows':len(profiles),'repetitions':len(reps)})
        sessions.append(meta);allfeatures.extend(features);allreps.extend(reps)
    write_csv(out/'features.csv',allfeatures);write_csv(out/'repetitions.csv',allreps)
    dump(out/'manifest.json',{'version':config['version'],'category':category,'start':start,'count':count,
        'master_seed':config['master_seed'],'config_sha256':sha(ROOT/'config.json'),
        'generator_sha256':sha(Path(__file__)),'forward_model_sha256':sha(ROOT/'prepared/forward_model.json'),
        'noise_calibration_sha256':sha(ROOT/'prepared/noise_calibration.json'),
        'template_metadata_sha256':sha(ROOT/'prepared/templates.json'),
        'features_sha256':sha(out/'features.csv'),'repetitions_sha256':sha(out/'repetitions.csv'),
        'sessions':sessions,'note':'Per-repetition profiles, not synchronized raw IMU recordings. All training-only. Unpaired sessions: each session is its own synthetic subject.'})
    print(f'{out.name}: {count} {category} sessions; {len(allreps)} leg-repetitions; {sum(s["rows"] for s in sessions)} rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    g=sub.add_parser('generate');g.add_argument('--category',choices=CLASSES,required=True)
    g.add_argument('--start',type=int,default=1);g.add_argument('--count',type=int,default=10);g.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.command=='prepare':prepare()
    else:
        if args.start<1 or args.count<1:raise ValueError('Positive start/count required')
        generate(args.category,args.start,args.count,args.out.resolve())
