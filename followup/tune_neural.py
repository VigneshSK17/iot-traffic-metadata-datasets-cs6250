"""Small validation-selected optimizer sweep on the fixed UNSW unseen-product split.

All candidate settings are frozen in plan.json before fitting. Test inference is
performed only for each family's validation-selected checkpoint, after selection
for both families has been saved. Existing results are read only.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
import torch

from models.cnn import FlowCNN
from models.lstm import Flows, FlowLSTM, train_model
from .data import assign_split, checksum, features, histories, load_data, write_json
from .experiment import neural_inference, parser, run, sample_endpoints, sanitize


LEARNING_RATES=(.0003,.001,.003)
WEIGHT_DECAYS=(0.,.0001)


def fingerprint(flows, selected):
    h=hashlib.sha256()
    for values in (flows.features,flows.labels,flows.lengths,flows.flow_ids,selected):
        a=np.ascontiguousarray(values)
        h.update(str((a.shape,a.dtype)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def prepare(input_path, baseline):
    frame,source=load_data(input_path,'unsw')
    saved_source=json.loads((baseline/'source.json').read_text())
    if source!=saved_source:
        raise ValueError('Source differs from saved baseline')
    frame,manifest=assign_split(frame,'unseen',42)
    frame=histories(frame,'unsw')
    membership=pl.read_parquet(baseline/'membership.parquet').to_pandas()
    pd.testing.assert_frame_equal(frame[['record_id','device_id','product_group','category','split']],
                                  membership,check_dtype=False,check_categorical=False)
    frame=frame[frame.split.isin(['train','validation'])].copy()
    numeric,categorical=features(frame,'unsw','rich')
    clean,_=sanitize(frame[numeric+categorical],numeric)
    prep=joblib.load(baseline/'preprocessing.joblib')
    transformed=pd.DataFrame(prep.transform(clean).astype(np.float32),index=frame.index)
    splits={}; selected={}; fingerprints={}
    for role,cap,sampling_seed in [('train',20000,42),('validation',4000,43)]:
        ids=frame.index[frame.split==role].to_numpy()
        labels=np.searchsorted(manifest['categories'],frame.loc[ids,'category'].to_numpy())
        splits[role]=Flows(transformed.loc[ids].to_numpy(),labels,frame.loc[ids,'context_length'].to_numpy(),ids)
        chosen=sample_endpoints(frame,role,cap,sampling_seed)
        selected[role]=np.searchsorted(ids,chosen)
        fingerprints[role]=fingerprint(splits[role],selected[role])
    return splits,selected,fingerprints,len(manifest['categories'])


def choose(candidates):
    # Ties retain the first candidate in the prespecified grid order.
    return max(candidates,key=lambda row:row['validation_macro_f1'])


def evaluate_selected(selection, expected_fingerprints):
    def runner(train,validation,test,train_ids,val_ids,count,model_name,output,epochs,width,lr,wd,model_seed=42):
        if fingerprint(train,train_ids)!=expected_fingerprints['train'] or fingerprint(validation,val_ids)!=expected_fingerprints['validation']:
            raise ValueError('Evaluation inputs differ from tuning inputs')
        if width!=1 or lr!=selection['learning_rate'] or wd!=selection['weight_decay'] or model_seed!=42:
            raise ValueError('Evaluation settings differ from frozen selection')
        factory=FlowCNN if model_name=='cnn' else FlowLSTM
        model=factory(train.features.shape[1],count)
        model.load_state_dict(torch.load(Path(selection['checkpoint']),weights_only=True))
        model.eval()
        shutil.copyfile(selection['checkpoint'],output/'ordered.pt')
        training=copy.deepcopy(selection['training'])
        training['architecture']=dict(width_multiplier=1,input_features=train.features.shape[1],classes=count,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            **({'channels':32} if model_name=='cnn' else {'hidden_size':64}))
        training['selection']='Grid candidate and checkpoint selected using known-product validation macro-F1 only.'
        return neural_inference(model,test),training
    return runner


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=Path('results/neural_tuning_check'))
    options=cli.parse_args(); root=options.output; root.mkdir(parents=True,exist_ok=False)
    input_path=Path('processed/unsw_iot_dataset.parquet')
    baseline_root=Path('results/neural_budget_check/runs')
    baseline={name:baseline_root/f'unsw_unseen_rich_42_{name}_30' for name in ['cnn','lstm']}
    source_paths=[input_path]
    for directory in baseline.values():
        source_paths.extend(directory/name for name in ['source.json','split.json','membership.parquet','preprocessing.joblib','ordered.pt','result.json'])
    before={str(p):checksum(p) for p in source_paths}
    write_json(root/'plan.json',dict(dataset='unsw',protocol='unseen',features='rich',assignment_seed=42,
        model_seed=42,learning_rates=LEARNING_RATES,weight_decays=WEIGHT_DECAYS,width_multiplier=1,
        optimizer='Adam',batch_size=256,maximum_epochs=30,early_stopping_patience=2,
        selection='Highest known-product validation macro-F1; ties keep the first grid candidate.',
        test_policy='Evaluate only validation-selected checkpoint per family, after both selections are frozen.',
        limitations=['Exploratory after prior test inspection.','Single partition and initialization.',
                    'Validation contains familiar products; this is not unseen-product validation.',
                    'A six-point optimizer search does not exhaust hyperparameters or architectures.'],
        source_sha256=before))
    torch.set_num_threads(4)
    splits,ids,fingerprints,count=prepare(input_path,baseline['cnn'])
    write_json(root/'training_input_fingerprints.json',fingerprints)
    trials=[]; selections={}
    for name,factory in [('cnn',FlowCNN),('lstm',FlowLSTM)]:
        candidates=[]
        reference=json.loads((baseline[name]/'result.json').read_text())
        for lr in LEARNING_RATES:
            for wd in WEIGHT_DECAYS:
                trial_id=f'{name}_lr{lr:g}_wd{wd:g}'
                output=root/'trials'/trial_id; output.mkdir(parents=True)
                args=argparse.Namespace(seed=42,epochs=30,batch_size=256,output=output,cic_reference=None,
                                        learning_rate=lr,weight_decay=wd)
                print(f'Tuning {trial_id} (validation only)',flush=True)
                started=time.monotonic()
                training=train_model(splits['train'],splits['validation'],ids['train'],ids['validation'],count,
                                     'ordered',args,torch.device('cpu'),model_factory=factory)
                candidate=dict(model=name,trial_id=trial_id,learning_rate=lr,weight_decay=wd,
                    validation_macro_f1=training['validation_macro_f1'],checkpoint=str(output/'ordered.pt'),
                    training=training,seconds=time.monotonic()-started)
                if lr==.001 and wd==0:
                    old=reference['neural_training']
                    if training['epochs']!=old['epochs'] or training['best_epoch']!=old['best_epoch']:
                        raise ValueError(f'{name}: baseline training did not reproduce exactly')
                    candidate['baseline_training_reproduced_exactly']=True
                write_json(output/'trial.json',candidate)
                candidates.append(candidate); trials.append(candidate)
                write_json(root/'trials.json',trials)
        selections[name]=choose(candidates)
        print(f'Selected {selections[name]["trial_id"]} using validation only',flush=True)
    write_json(root/'selection.json',dict(frozen_before_any_test_inference=True,selections=selections))
    del splits
    comparisons=[]
    for name in ['cnn','lstm']:
        winner=selections[name]
        args=parser().parse_args(['--input',str(input_path),'--dataset','unsw','--protocol','unseen',
            '--features','rich','--seed','42','--model',name,'--neural-epochs','30',
            '--neural-learning-rate',str(winner['learning_rate']),'--neural-weight-decay',str(winner['weight_decay']),
            '--output',str(root/'runs'/f'unsw_unseen_rich_42_{name}_selected')])
        report=run(args,neural_runner=evaluate_selected(winner,fingerprints))
        matched={file:checksum(args.output/file)==checksum(baseline[name]/file)
                 for file in ['source.json','split.json','membership.parquet']}
        if not all(matched.values()): raise ValueError('Baseline partition mismatch')
        ref=json.loads((baseline[name]/'result.json').read_text())
        comparisons.append(dict(model=name,selected_trial=winner['trial_id'],
            validation_baseline=ref['neural_training']['validation_macro_f1'],validation_tuned=winner['validation_macro_f1'],
            record_f1_baseline=ref['record']['macro_f1'],record_f1_tuned=report['record']['macro_f1'],
            record_f1_delta=report['record']['macro_f1']-ref['record']['macro_f1'],
            observation_f1_baseline=ref['observation_60s']['macro_f1'],observation_f1_tuned=report['observation_60s']['macro_f1'],
            matched_baseline_artifacts=matched))
        write_json(root/'comparison.json',dict(comparisons=comparisons))
    assert all(checksum(p)==value for p,value in before.items()),'An original input changed'
    write_json(root/'provenance.json',dict(original_inputs_unchanged=True,source_sha256=before,
        code_sha256={str(p):checksum(p) for p in map(Path,['followup/tune_neural.py','followup/experiment.py','models/cnn.py','models/lstm.py'])},
        versions={p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','polars','scikit-learn']}))
    print('Finished validation-selected tuning comparison',flush=True)


if __name__=='__main__': main()
