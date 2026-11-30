#!/usr/bin/env python3
"""Two-node Slurm/NCCL study: one or two GPU-bound ranks per node."""
import argparse,csv,hashlib,json,math,os
from pathlib import Path
import statistics,subprocess,re
COUNTS=(16384,262147,4194304)

def validate(records,world,elements,seed):
    if len(records)!=world or sorted(r['rank'] for r in records)!=list(range(world)):raise ValueError('missing/duplicate ranks')
    hosts={r['host'] for r in records}
    if len(hosts)!=2 or any(sum(r['host']==host for r in records)!=world//2 for host in hosts):raise ValueError('expected two nodes with balanced ranks')
    if len({r['uuid'] for r in records})!=world:raise ValueError('GPU assignments are not unique')
    if len({r['nccl_version'] for r in records})!=1:raise ValueError('NCCL versions differ')
    for r in records:
        if any(r[k]!=v for k,v in dict(world=world,elements=elements,seed=seed,iterations=20,warmups=5).items()):raise ValueError('rank workload mismatch')
        if not r['host'] or not re.fullmatch('[0-9a-f]{32}',r['uuid']):raise ValueError('missing host/GPU UUID')
        if r['nccl_version']<=0 or r['nccl_version']!=r['header_version'] or r['device']!='Tesla T4':raise ValueError('GPU/NCCL metadata mismatch')
        if not math.isfinite(r['host_wall_ms']) or r['host_wall_ms']<=0 or not math.isfinite(r['max_abs_error']) or not 0<=r['max_abs_error']<=2e-3:raise ValueError('invalid rank measurement')
    ms=max(r['host_wall_ms'] for r in records)
    return dict(world=world,elements=elements,payload_bytes=elements*4,max_rank_mean_ms=ms,
        algorithm_gbps=elements*4/(ms*1e6),bus_gbps=elements*4/(ms*1e6)*2*(world-1)/world,
        max_abs_error=max(r['max_abs_error'] for r in records))

def summarize(rows):
    result=[]
    for world in (2,4):
        for count in COUNTS:
            group=[r for r in rows if r['world']==world and r['elements']==count]
            if sorted(r['trial'] for r in group)!=[1,2,3,4]:raise ValueError('incomplete distributed workload')
            times=[r['max_rank_mean_ms'] for r in group];ms=statistics.median(times)
            result.append(dict(world=world,elements=count,payload_bytes=count*4,trials=4,median_max_rank_mean_ms=ms,
                min_ms=min(times),max_ms=max(times),algorithm_gbps=count*4/(ms*1e6),bus_gbps=count*4/(ms*1e6)*2*(world-1)/world,
                max_abs_error=max(r['max_abs_error'] for r in group)))
    return result

def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--rendezvous',type=Path,required=True)
    a=p.parse_args()
    if 'SLURM_JOB_ID' not in os.environ:raise RuntimeError('Slurm allocation required')
    out=a.output;out.mkdir(parents=True,exist_ok=False);rows=[]
    tasks=[dict(world=world,elements=e,trial=t,seed=8100+t) for world in (2,4) for e in COUNTS for t in range(1,5)]
    m=dict(status='running',tasks=tasks,completed=0,executable=str(a.executable.resolve()),executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        timing='max_of_rank_mean_completed_operation_ms',iterations=20,warmups=5)
    def save():(out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    save()
    try:
        for task in tasks:
            world,e,t,seed=task['world'],task['elements'],task['trial'],task['seed'];label=f'w{world}-e{e}-t{t}'
            dest=out/label;dest.mkdir();rendezvous=a.rendezvous/label
            command=['srun','--nodes=2','--ntasks='+str(world),'--ntasks-per-node='+str(world//2),'--gpus-per-task=1','--gpu-bind=single:1','--kill-on-bad-exit=1','--time=00:03:00',
                str(a.executable.resolve()),'--rendezvous-dir',str(rendezvous.resolve()),'--output-dir',str(dest.resolve()),'--elements',str(e),'--seed',str(seed),'--iterations','20','--warmups','5']
            record=dict(command=command,task=task,status='running',returncode=None)
            def record_save():(dest/'command.json').write_text(json.dumps(record,indent=2)+'\n')
            record_save()
            try:
                with (dest/'stdout.log').open('w') as stdout,(dest/'stderr.log').open('w') as stderr:
                    process=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=240)
                record['returncode']=process.returncode
                if process.returncode:raise RuntimeError(label+' failed')
                records=[json.loads((dest/f'rank-{r}.json').read_text()) for r in range(world)]
                row=validate(records,world,e,seed);row.update(trial=t,seed=seed);rows.append(row)
                record['status']='complete';record_save()
            except BaseException as error:
                record.update(status='failed',error=str(error));record_save();raise
            csv_write(out/'trials.csv',rows);m['completed']+=1;save();print('Completed',label,flush=True)
        csv_write(out/'summary.csv',summarize(rows));m['status']='complete';save()
    except BaseException as error:m.update(status='failed',error=str(error));save();raise

if __name__=='__main__':main()
