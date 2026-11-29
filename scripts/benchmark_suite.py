#!/usr/bin/env python3
"""Repeated blocking host-wall AllReduce measurements inside a GPU allocation."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess

COUNTS=(1,17,256,1003,4096,16384,262147,1048576,4194304,16777216)
BACKENDS=('nccl','host_staged')
HEADER=('backend','gpus','elements','payload_bytes','host_wall_ms','algorithm_gbps','bus_gbps','max_abs_error')
FIELDS=('trial','seed','iterations','warmups','order')+HEADER

def now():return datetime.now(timezone.utc).isoformat()

def save_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def quantile(values,q):
    values=sorted(values);p=(len(values)-1)*q;lo=int(p);hi=math.ceil(p)
    return values[lo]+(values[hi]-values[lo])*(p-lo)

def parse_output(text,gpus,elements):
    reader=csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ())!=HEADER:raise ValueError('unexpected collective CSV header')
    rows=list(reader)
    if len(rows)!=2 or sorted(r['backend'] for r in rows)!=sorted(BACKENDS):raise ValueError('missing/duplicate backend')
    for row in rows:
        for key in ('gpus','elements','payload_bytes'):row[key]=int(row[key])
        if (row['gpus'],row['elements'],row['payload_bytes'])!=(gpus,elements,elements*4):raise ValueError('workload mismatch')
        for key in HEADER[4:]:
            row[key]=float(row[key])
            if not math.isfinite(row[key]) or row[key]<0:raise ValueError('invalid numerical result')
        if row['host_wall_ms']<=0:raise ValueError('nonpositive timing')
        bandwidth=elements*4/(row['host_wall_ms']*1e6)
        if not math.isclose(row['algorithm_gbps'],bandwidth,rel_tol=1e-7):raise ValueError('incorrect algorithm bandwidth')
        bus=bandwidth*2*(gpus-1)/gpus if row['backend']=='nccl' else 0
        if not math.isclose(row['bus_gbps'],bus,rel_tol=1e-7,abs_tol=1e-15):raise ValueError('incorrect bus bandwidth')
    return rows

def summarize(rows):
    groups={}
    for row in rows:
        key=(int(row['gpus']),int(row['elements']),row['backend']);groups.setdefault(key,[]).append(row)
    summary=[]
    for (gpus,elements,backend),samples in sorted(groups.items()):
        times=[float(r['host_wall_ms']) for r in samples];median=statistics.median(times);bw=elements*4/(median*1e6)
        summary.append(dict(gpus=gpus,elements=elements,payload_bytes=elements*4,backend=backend,trials=len(samples),
            median_ms=median,min_ms=min(times),p25_ms=quantile(times,.25),p75_ms=quantile(times,.75),max_ms=max(times),
            algorithm_gbps=bw,bus_gbps=bw*2*(gpus-1)/gpus if backend=='nccl' else 0,
            max_abs_error=max(float(r['max_abs_error']) for r in samples)))
    for row in summary:
        baseline=next(r for r in summary if (r['gpus'],r['elements'],r['backend'])==(row['gpus'],row['elements'],'host_staged'))
        row['speedup_over_host_staged']=baseline['median_ms']/row['median_ms']
    return summary

def run_suite(executable,destination,trials=4,iterations=20,warmups=5,gpus=2,counts=COUNTS,timeout=180):
    if trials not in range(4,101,2):raise ValueError('trials must be even in [4,100]')
    if not 1<=gpus<=16 or not 1<=iterations<=10000 or not 1<=warmups<=10000:raise ValueError('invalid benchmark options')
    if not counts or len(set(counts))!=len(counts) or any(not 1<=c<=16777216 for c in counts):raise ValueError('invalid element counts')
    executable=Path(executable).resolve()
    if not executable.is_file():raise FileNotFoundError(executable)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False);raw=destination/'raw';raw.mkdir()
    tasks=[dict(elements=count,trial=trial,seed=4000+trial,order=(trial-1)%2+1) for count in counts for trial in range(1,trials+1)]
    random.Random(20261129).shuffle(tasks)
    env=dict(os.environ,NCCL_DEBUG='WARN');env.pop('NCCL_DEBUG_SUBSYS',None);env.pop('NCCL_DEBUG_LEVELS',None)
    manifest=dict(schema_version=1,status='running',start_utc=now(),completed_trials=0,tasks=tasks,gpus=gpus,
        iterations=iterations,warmups=warmups,shuffle_seed=20261129,backends=BACKENDS,nccl_debug='WARN',
        nccl_debug_subsys='unset',nccl_debug_levels='unset',executable=str(executable),
        executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
        timing='steady_clock host wall; both backends synchronize every rank stream after EVERY operation; warmups and validation excluded',
        reference='independent CPU FP32 sum of original rank inputs; validate every rank before and after timing',
        validation_atol=1e-4,validation_rtol=1e-3,
        scope='single-process multi-GPU NCCL sum AllReduce versus simple pageable host staging; no custom GPU transport')
    save_json(destination/'manifest.json',manifest);samples=[]
    try:
        with (destination/'trials.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader()
            for index,task in enumerate(tasks,1):
                command=[str(executable),str(gpus),str(task['elements']),'--seed',str(task['seed']),'--iterations',str(iterations),
                         '--warmups',str(warmups),'--order',str(task['order'])]
                label='%03d_%d_trial%d'%(index,task['elements'],task['trial'])
                try:result=subprocess.run(command,capture_output=True,text=True,timeout=timeout,env=env)
                except subprocess.TimeoutExpired as error:
                    for suffix,value in (('stdout.csv',error.stdout),('stderr.log',error.stderr)):
                        if isinstance(value,bytes):value=value.decode(errors='replace')
                        (raw/(label+'.'+suffix)).write_text(value or '')
                    save_json(raw/(label+'.json'),dict(command=command,status='timeout'))
                    raise RuntimeError('trial timed out: '+label) from error
                (raw/(label+'.stdout.csv')).write_text(result.stdout);(raw/(label+'.stderr.log')).write_text(result.stderr)
                save_json(raw/(label+'.json'),dict(command=command,returncode=result.returncode))
                if result.returncode:raise RuntimeError('trial failed (exit %d): %s'%(result.returncode,label))
                for parsed in parse_output(result.stdout,gpus,task['elements']):
                    row={k:task[k] for k in ('trial','seed','order')};row.update(iterations=iterations,warmups=warmups);row.update(parsed)
                    writer.writerow(row);samples.append(row)
                stream.flush();manifest['completed_trials']=index;save_json(destination/'manifest.json',manifest)
                print('Completed collective %d/%d: %s'%(index,len(tasks),label),flush=True)
        summary=summarize(samples)
        with (destination/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
        manifest.update(status='complete',end_utc=now());save_json(destination/'manifest.json',manifest);return summary
    except BaseException as error:
        manifest.update(status='failed',end_utc=now(),error=str(error));save_json(destination/'manifest.json',manifest);raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--trials',type=int,default=4);parser.add_argument('--iterations',type=int,default=20)
    parser.add_argument('--warmups',type=int,default=5);parser.add_argument('--gpus',type=int,default=2)
    args=parser.parse_args();run_suite(args.executable,args.output,args.trials,args.iterations,args.warmups,args.gpus)

if __name__=='__main__':main()
