#!/usr/bin/env python3
"""Capture actual CUDA activity traces; no performance comparison from these runs."""
import argparse,ctypes,hashlib,json,math,os
from pathlib import Path
import subprocess,sys

def intervals_overlap(a,b):
    # Merge intersections so multiple NCCL kernels do not double count duration.
    pieces=sorted((max(x[0],y[0]),min(x[1],y[1])) for x in a for y in b if min(x[1],y[1])>max(x[0],y[0]))
    merged=[]
    for start,end in pieces:
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((start,end))
    return sum(end-start for start,end in merged)

def analyze(trace,mode):
    events=trace['traceEvents'];devices={}
    for event in events:
        if event.get('cat')!='kernel' or event.get('ph')!='X':continue
        name=event.get('name','')
        kind='compute' if 'independent_compute' in name else 'comm' if ('ncclDevKernel' in name or 'ncclKernel' in name) else None
        if kind is None:continue
        device=int(event['args']['device']);start=float(event['ts']);duration=float(event['dur'])
        if not math.isfinite(start) or not math.isfinite(duration) or duration<=0:raise ValueError('invalid GPU activity span')
        devices.setdefault(device,dict(compute=[],comm=[]))[kind].append((start,start+duration))
    if len(devices)!=2 or any(device<0 for device in devices):raise ValueError('CUDA activity missing from one or both GPUs')
    result=[]
    for device,spans in sorted(devices.items()):
        if len(spans['compute'])!=2 or len(spans['comm'])<2:raise ValueError('missing expected compute/communication kernels')
        overlap=intervals_overlap(spans['compute'],spans['comm'])
        if mode=='serial' and overlap>0.001:raise ValueError('serial control has overlapping GPU activities')
        result.append(dict(device=device,compute_kernels=len(spans['compute']),communication_kernels=len(spans['comm']),overlap_us=overlap,overlap_observed=overlap>0.001))
    return result

def worker(library,mode,trace):
    import torch
    from torch.profiler import profile,ProfilerActivity,record_function
    if torch.cuda.device_count()!=2:raise RuntimeError('exactly two Slurm-visible GPUs required')
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():raise RuntimeError('CUDA profiler activity unavailable')
    for device in (0,1):
        with torch.cuda.device(device):torch.cuda.synchronize()
    lib=ctypes.CDLL(str(library.resolve()));fn=lib.collectiveforge_overlap_run
    fn.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_char_p)];fn.restype=ctypes.c_int
    arguments=[b'collectiveforge_trace',b'2',b'262147',b'131072',b'4096',b'--iterations',b'1',b'--warmups',b'1',b'--path',mode.encode()]
    argv=(ctypes.c_char_p*len(arguments))(*arguments)
    trace.with_suffix('.environment.json').write_text(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,
        devices=[torch.cuda.get_device_name(i) for i in (0,1)]),indent=2)+'\n')
    original_device=torch.cuda.current_device()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        with record_function('collectiveforge_'+mode):
            status=fn(len(arguments),argv)
            torch.cuda.set_device(original_device)
            if status:raise RuntimeError('native trace workload failed')
    prof.export_chrome_trace(str(trace))

def main():
    p=argparse.ArgumentParser();p.add_argument('--library',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--worker',choices=('serial','concurrent'));p.add_argument('--trace',type=Path)
    a=p.parse_args()
    if a.worker:
        if a.trace is None:p.error('--trace required')
        worker(a.library,a.worker,a.trace);return
    if a.output is None:p.error('--output required')
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    m=dict(status='running',library=str(a.library.resolve()),library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),completed=[])
    def save():(out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    save()
    try:
        for mode in ('serial','concurrent'):
            trace=(out/(mode+'.trace.json')).resolve()
            command=[sys.executable,str(Path(__file__).resolve()),'--library',str(a.library.resolve()),'--worker',mode,'--trace',str(trace)]
            record=dict(command=command,status='running',returncode=None)
            def rec_save():(out/(mode+'.command.json')).write_text(json.dumps(record,indent=2)+'\n')
            rec_save()
            try:
                with (out/(mode+'.stdout.log')).open('w') as stdout,(out/(mode+'.stderr.log')).open('w') as stderr:
                    process=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=240)
                record['returncode']=process.returncode
                if process.returncode:raise RuntimeError('trace worker failed')
                result=analyze(json.loads(trace.read_text()),mode)
                (out/(mode+'.analysis.json')).write_text(json.dumps(result,indent=2)+'\n')
                record['status']='complete';rec_save()
            except BaseException as error:record.update(status='failed',error=str(error));rec_save();raise
            m['completed'].append(mode);save()
        m['status']='complete';save()
    except BaseException as error:m.update(status='failed',error=str(error));save();raise

if __name__=='__main__':main()
