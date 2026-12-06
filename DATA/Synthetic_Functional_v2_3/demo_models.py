"""Train and run two demonstrations with NumPy softmax regression, no ML libraries.

Exercise: three classes. Severity: separate three-class heads for heel slide and
seated extension. Sit-to-stand has no severity head. Evaluation distinguishes
real observed exercises from held-out-donor synthetic severity scenarios.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from generate_v2 import ROOT,FEATURE_NAMES,read,dump,write_csv,simulate_session,sha
from assemble_v2 import rows

EXERCISES=['heel_slide','seated_knee_extension','sit_to_stand']
SEVERITIES=['baseline','moderate','severe']

def matrix(records,names):
    x=np.array([[float(r[k]) for k in names] for r in records])
    if len(records)==0 or not np.isfinite(x).all():raise ValueError('Empty or nonfinite feature input')
    return x

def weights(records,target):
    # Equal real/synthetic pool mass, donor mass within pool, and class mass per donor.
    groups=Counter((str(r['is_synthetic']),r['donor_person_id'],r[target]) for r in records)
    pools={k[0] for k in groups};people={p:{k[1] for k in groups if k[0]==p} for p in pools}
    classes={(p,d):{k[2] for k in groups if k[:2]==(p,d)} for p in pools for d in people[p]}
    w=[]
    for r in records:
        p=str(r['is_synthetic']);d=r['donor_person_id'];label=r[target]
        w.append(1/(len(pools)*len(people[p])*len(classes[(p,d)])*groups[(p,d,label)]))
    w=np.array(w);return w/w.sum()

def probabilities(x,coef):
    scores=x@coef;scores-=scores.max(axis=1,keepdims=True)
    p=np.exp(scores);return p/p.sum(axis=1,keepdims=True)

def fit(records,target,labels,names=FEATURE_NAMES):
    x=matrix(records,names);y=np.array([labels.index(r[target]) for r in records]);w=weights(records,target)
    if set(y)!=set(range(len(labels))):raise ValueError('Every class must occur in training')
    mean=np.sum(x*w[:,None],axis=0);scale=np.maximum(np.sqrt(np.sum(w[:,None]*(x-mean)**2,axis=0)),1e-6)
    z=np.column_stack([np.ones(len(x)),(x-mean)/scale]);coef=np.zeros((z.shape[1],len(labels)))
    alpha=.01;penalty=np.ones(z.shape[1]);penalty[0]=0
    step=1/(.5*np.linalg.eigvalsh(z.T@(w[:,None]*z)).max()+alpha+1e-8)
    target_matrix=np.eye(len(labels))[y]
    for _ in range(1200):
        grad=z.T@(w[:,None]*(probabilities(z,coef)-target_matrix))+alpha*penalty[:,None]*coef
        coef-=step*grad
    return {'algorithm':'NumPy softmax regression','alpha':alpha,'iterations':1200,'target':target,'classes':labels,
        'feature_names':list(names),'mean':mean.tolist(),'scale':scale.tolist(),'coef':coef.tolist(),
        'training_donors':sorted({r['donor_person_id'] for r in records}),'training_rows':len(records),
        'probabilities_calibrated':False}

def predict(model,records):
    x=matrix(records,model['feature_names']);z=np.column_stack([np.ones(len(x)),(x-np.array(model['mean']))/np.array(model['scale'])])
    p=probabilities(z,np.array(model['coef']))
    return [model['classes'][i] for i in p.argmax(axis=1)],p

def metrics(truth,predicted,labels):
    # Extra column records abstention/not_modelled as an error for eligible movements.
    cm=np.zeros((len(labels),len(labels)+1),dtype=int)
    for a,b in zip(truth,predicted):cm[labels.index(a),labels.index(b) if b in labels else len(labels)]+=1
    tp=np.diag(cm[:,:len(labels)]);precision=tp/np.maximum(cm[:,:len(labels)].sum(axis=0),1)
    recall=tp/np.maximum(cm.sum(axis=1),1);f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return {'rows':len(truth),'accuracy':float(tp.sum()/cm.sum()),'macro_f1':float(f1.mean()),
        'recall_by_class':dict(zip(labels,recall.tolist())),'f1_by_class':dict(zip(labels,f1.tolist())),
        'confusion_rows':labels,'confusion_columns':labels+['not_modelled_or_other'],'confusion_matrix':cm.tolist()}

def evaluate(model,records):
    predicted,_=predict(model,records)
    return metrics([r[model['target']] for r in records],predicted,model['classes'])

def routed_predictions(models,records):
    exercise,ep=predict(models['exercise'],records);result=[]
    for i,(r,e) in enumerate(zip(records,exercise)):
        severity='not_modelled';sp=None
        if e in models['severity']:
            values,p=predict(models['severity'][e],[r]);severity=values[0];sp=dict(zip(SEVERITIES,p[0].tolist()))
        result.append({'session_id':r.get('session_id','real'),'rep_id':r.get('rep_id',r.get('template_key',str(i))),
            'predicted_exercise':e,'exercise_max_probability':float(ep[i].max()),'predicted_movement_label':severity,
            **{f'severity_probability_{label}':None if sp is None else sp[label] for label in SEVERITIES}})
    return result

def heldout_scenarios(config,records,arrays,forward,noise):
    output=[]
    # These evaluation-only descendants never enter the main training cohort.
    for person,split,offset in [('P07','validation',10000),('P08','test',20000)]:
        # v2.3: ten unpaired sessions per class, each with its own draws. Only one held-out
        # donor exists per split, so all three classes necessarily come from that one person.
        for number in range(offset+1,offset+11):
            for category in SEVERITIES:
                _,_,_,features=simulate_session(category,number,config,records,arrays,forward,noise,
                    include_profiles=False,donor_override=person)
                for r in features:r['split']=split;output.append(r)
    return output

def train():
    config=read(ROOT/'config.json');summary=read(ROOT/'combined/validation_summary.json')
    if summary['status']!='PASS':raise ValueError('Assemble and validate cohort first')
    real=rows(ROOT/'prepared/real_baseline_features.csv');observed_train=[r for r in real if r['split']=='train']
    baseline=rows(ROOT/'combined/exercise_baseline_features.csv')
    augmented=rows(ROOT/'combined/exercise_all_scenarios_unique_features.csv')
    severity=rows(ROOT/'combined/severity_features.csv')
    for pool in [observed_train,baseline,augmented,severity]:
        assert {r['donor_person_id'] for r in pool}<=set(config['train_people'])
    alternatives={'real_only':fit(observed_train,'exercise',EXERCISES),
        'real_plus_baseline':fit(observed_train+baseline,'exercise',EXERCISES),
        'real_plus_all_scenarios':fit(observed_train+augmented,'exercise',EXERCISES)}
    models={'version':config['version'],'exercise':alternatives['real_plus_all_scenarios'],'severity':{}}
    duration={};textile_only={}
    for e in config['severity_exercises']:
        subset=[r for r in severity if r['exercise']==e]
        models['severity'][e]=fit(subset,'movement_label',SEVERITIES)
        duration[e]=fit(subset,'movement_label',SEVERITIES,['duration_s'])
        textile_only[e]=fit(subset,'movement_label',SEVERITIES,[k for k in FEATURE_NAMES if k!='duration_s'])
    meta=read(ROOT/'prepared/templates.json')
    with np.load(ROOT/'prepared/templates.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    forward=read(ROOT/'prepared/forward_model.json');noise=read(ROOT/'prepared/noise_calibration.json')
    assert all(set(m['training_people'])==set(config['train_people']) for m in forward.values())
    assert set(noise['train_people'])==set(config['train_people'])
    heldout=heldout_scenarios(config,meta['records'],arrays,forward,noise)
    out=ROOT/'evaluation';out.mkdir(exist_ok=True)
    write_csv(out/'heldout_synthetic_features.csv',heldout)
    report={'fixed_hyperparameters':{'alpha':.01,'iterations':1200},'no_test_based_selection':True,
        'training_people':config['train_people'],'validation_person':'P07','test_person':'P08',
        'real_exercise':{},'synthetic_scenarios':{},'limits':[
            'Only one real donor in validation and one in test; repetitions are not independent participants.',
            'Synthetic severity evaluation tests the declared generator on held-out donors, not real impairment.',
            'Per-exercise severity metrics route with known exercise labels; cascade metrics use predicted exercise.',
            'All inputs are presegmented repetitions; no live repetition detector or clinical grade predictor.',
            'No hyperparameters or generation ranges are selected against these reported scores.']}
    for split in ['validation','test']:
        rr=[r for r in real if r['split']==split]
        report['real_exercise'][split]={name:evaluate(model,rr) for name,model in alternatives.items()}
        ss=[r for r in heldout if r['split']==split];eligible=[r for r in ss if r['severity_eligible']==1]
        route=routed_predictions(models,eligible)
        perexercise={}
        for e in config['severity_exercises']:
            sub=[r for r in eligible if r['exercise']==e]
            perexercise[e]={'all_features':evaluate(models['severity'][e],sub),'duration_only':evaluate(duration[e],sub),
                'textile_only':evaluate(textile_only[e],sub)}
        report['synthetic_scenarios'][split]={'exercise':evaluate(models['exercise'],ss),
            'severity_with_known_exercise':perexercise,
            'severity_with_predicted_exercise':metrics([r['movement_label'] for r in eligible],[r['predicted_movement_label'] for r in route],SEVERITIES),
            'joint_exercise_and_severity_accuracy':float(np.mean([a['exercise']==b['predicted_exercise'] and a['movement_label']==b['predicted_movement_label'] for a,b in zip(eligible,route)])),
            'unique_donors':len({r['donor_person_id'] for r in ss}),'synthetic_sessions':len({r['session_id'] for r in ss})}
    models['source_checksums']={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'config.json',ROOT/'combined/features_all.csv',ROOT/'prepared/real_baseline_features.csv',Path(__file__)]}
    dump(ROOT/'models/demo_models.json',models);dump(out/'results.json',report)
    dump(out/'exercise_comparison_models.json',alternatives)
    write_csv(out/'example_predictions.csv',routed_predictions(models,augmented[:30]))
    print({'real_exercise_test_macro_f1':{k:v['macro_f1'] for k,v in report['real_exercise']['test'].items()},
        'synthetic_test_severity_macro_f1':{e:v['all_features']['macro_f1'] for e,v in report['synthetic_scenarios']['test']['severity_with_known_exercise'].items()},
        'synthetic_test_joint_accuracy':report['synthetic_scenarios']['test']['joint_exercise_and_severity_accuracy']})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('train');q=sub.add_parser('predict');q.add_argument('--features',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.command=='train':train()
    else:write_csv(args.out,routed_predictions(read(ROOT/'models/demo_models.json'),rows(args.features)))
