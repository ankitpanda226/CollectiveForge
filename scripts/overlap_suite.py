#!/usr/bin/env python3
"""Repeated independent-work scheduling study; preserve every process record."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

PATHS=('comm_only','compute_only','serial','concurrent')
SHAPES=tuple((elements,131072,rounds) for elements in (16384,262147,4194304) for rounds in (512,4096))
FIELDS=('path','gpus','elements','payload_bytes','compute_elements','rounds','host_wall_ms','comm_max_abs_error','compute_max_abs_error')

def tasks():
    return [dict(elements=e,compute_elements=c,rounds=r,trial=t+1,seed=7201+t,order=t%4+1)
            for e,c,r in SHAPES for t in range(8)]

def parse_result(stdout,stderr,task):
    reader=csv.DictReader(io.StringIO(stdout));rows=list(reader)
    if tuple(reader.fieldnames or ())!=FIELDS or len(rows)!=4:raise ValueError('missing/malformed four-path CSV')
    expected=PATHS[task['order']-1:]+PATHS[:task['order']-1]
    if tuple(r['path'] for r in rows)!=expected:raise ValueError('path rotation mismatch')
    label=('experiment=independent_fp32_fma timing=host_wall_sync_both_streams_each_iteration'
           f" seed={task['seed']} iterations=20 warmups=5 order={task['order']} stream_flags=nonblocking NCCL_DEBUG=WARN")
    if label not in stderr:raise ValueError('timing/seed/environment metadata mismatch')
    devices=re.findall(r'^device=(.+) compute=(\d+\.\d+)$',stderr,re.M)
    version=re.search(r'nccl_runtime_version=(\d+) header_version=(\d+)',stderr)
    if len(devices)!=2 or not version or version[1]!=version[2]:raise ValueError('GPU/NCCL metadata mismatch')
    parsed=[]
    for row in rows:
        if None in row:raise ValueError('extra CSV fields')
        for key,want in dict(gpus=2,elements=task['elements'],payload_bytes=task['elements']*4,
                             compute_elements=task['compute_elements'],rounds=task['rounds']).items():
            if int(row[key])!=want:raise ValueError('workload identity mismatch')
        ms=float(row['host_wall_ms'])
        if not math.isfinite(ms) or ms<=0:raise ValueError('invalid timing')
        errors={}
        for key,active,limit in (('comm_max_abs_error',row['path']!='compute_only',2e-3),
                                 ('compute_max_abs_error',row['path']!='comm_only',2e-5)):
            if active:
                value=float(row[key])
                if not math.isfinite(value) or not 0<=value<=limit:raise ValueError('invalid reference error')
                errors[key]=value
            else:
                if row[key]!='':raise ValueError('inactive output must not claim validation')
                errors[key]=''
        parsed.append(dict(path=row['path'],gpus=2,elements=task['elements'],payload_bytes=task['elements']*4,
            compute_elements=task['compute_elements'],rounds=task['rounds'],trial=task['trial'],seed=task['seed'],
            order=task['order'],host_wall_ms=ms,**errors,devices=';'.join(d[0] for d in devices),nccl_version=int(version[1])))
    return parsed

def summarize(rows):
    summaries=[]
    for e,c,r in SHAPES:
        group=[row for row in rows if tuple(int(row[k]) for k in ('elements','compute_elements','rounds'))==(e,c,r)]
        if len(group)!=32:raise ValueError('incomplete workload')
        serial=statistics.median(float(row['host_wall_ms']) for row in group if row['path']=='serial')
        for path in PATHS:
            selected=[row for row in group if row['path']==path]
            if sorted(int(row['trial']) for row in selected)!=list(range(1,9)):raise ValueError('duplicate/missing trials')
            values=[float(row['host_wall_ms']) for row in selected];median=statistics.median(values)
            q1,_,q3=statistics.quantiles(values,n=4,method='inclusive')
            summaries.append(dict(path=path,elements=e,payload_bytes=e*4,compute_elements=c,rounds=r,trials=8,
                median_host_wall_ms=median,min_host_wall_ms=min(values),q1_host_wall_ms=q1,q3_host_wall_ms=q3,max_host_wall_ms=max(values),
                serial_over_concurrent=serial/median if path=='concurrent' else ''))
    return summaries

def run_trial(executable,task,out,timeout=240):
    label=f"e{task['elements']}-c{task['compute_elements']}-r{task['rounds']}-t{task['trial']}"
    prefix=out/label
    command=[str(executable),'2',str(task['elements']),str(task['compute_elements']),str(task['rounds']),
             '--seed',str(task['seed']),'--order',str(task['order']),'--iterations','20','--warmups','5']
    record=dict(command=command,task=task,status='running',returncode=None)
    def save():prefix.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    try:
        with prefix.with_suffix('.stdout.csv').open('w') as stdout,prefix.with_suffix('.stderr.log').open('w') as stderr:
            result=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=timeout)
        record['returncode']=result.returncode
        if result.returncode:raise RuntimeError('worker failed with exit '+str(result.returncode))
        rows=parse_result(prefix.with_suffix('.stdout.csv').read_text(),prefix.with_suffix('.stderr.log').read_text(),task)
        record['status']='complete';save();return rows
    except BaseException as error:
        record.update(status='failed',error=str(error));save();raise

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();exe=args.executable.resolve();out=args.output
    if not exe.is_file():parser.error('executable not found')
    out.mkdir(parents=True,exist_ok=False);raw=out/'raw';raw.mkdir();schedule=tasks();rows=[]
    manifest=dict(status='running',experiment='independent_fp32_fma',timing='host_wall_sync_both_streams_each_iteration',
        executable=str(exe),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),tasks=schedule,
        iterations=20,warmups=5,completed_trials=0)
    def save():(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    try:
        for task in schedule:
            rows.extend(run_trial(exe,task,raw));write_csv(out/'trials.csv',rows)
            manifest['completed_trials']+=1;save();print('Completed',manifest['completed_trials'],'/',len(schedule),flush=True)
        write_csv(out/'summary.csv',summarize(rows));manifest['status']='complete';save()
    except BaseException as error:
        manifest.update(status='failed',error=str(error));save();raise

if __name__=='__main__':main()
