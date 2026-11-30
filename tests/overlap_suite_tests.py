"""Protocol fixtures only; these tests perform no GPU execution."""
import copy
import csv
import io
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import overlap_suite as suite

def fixture(task):
    output=io.StringIO();writer=csv.writer(output);writer.writerow(suite.FIELDS)
    paths=suite.PATHS[task['order']-1:]+suite.PATHS[:task['order']-1]
    for path in paths:
        writer.writerow((path,2,task['elements'],task['elements']*4,task['compute_elements'],task['rounds'],
            {'comm_only':2,'compute_only':3,'serial':5,'concurrent':4}[path],
            '' if path=='compute_only' else 0,'' if path=='comm_only' else 0))
    metadata=('experiment=independent_fp32_fma timing=host_wall_sync_both_streams_each_iteration'
        f" seed={task['seed']} iterations=20 warmups=5 order={task['order']} stream_flags=nonblocking NCCL_DEBUG=WARN\n"
        'device=Fixture GPU compute=7.5\ndevice=Fixture GPU compute=7.5\nnccl_runtime_version=22903 header_version=22903\n')
    return output.getvalue(),metadata

class ProtocolTests(unittest.TestCase):
    def test_plan_and_summaries(self):
        tasks=suite.tasks();self.assertEqual(len(tasks),48);rows=[]
        for shape in suite.SHAPES:
            group=[t for t in tasks if (t['elements'],t['compute_elements'],t['rounds'])==shape]
            self.assertEqual(sorted(t['order'] for t in group),[1,1,2,2,3,3,4,4])
        for task in tasks:rows.extend(suite.parse_result(*fixture(task),task))
        self.assertEqual(len(rows),192);summaries=suite.summarize(rows);self.assertEqual(len(summaries),24)
        for row in summaries:
            if row['path']=='concurrent':self.assertEqual(row['serial_over_concurrent'],1.25)
        bad=copy.deepcopy(rows);bad[0]=copy.deepcopy(bad[4])
        with self.assertRaises(ValueError):suite.summarize(bad)

    def test_reject_bad_evidence(self):
        task=suite.tasks()[0];out,err=fixture(task)
        for bad_out,bad_err in ((out.replace('comm_only','serial'),err),(out.replace(',2,',',3,',1),err),
                                (out.replace(',2,0,',',nan,0,',1),err),(out,err.replace('WARN','INFO')),
                                (out,err.replace('header_version=22903','header_version=22800'))):
            with self.assertRaises(ValueError):suite.parse_result(bad_out,bad_err,task)

    def test_worker_failure_and_timeout_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);exe=root/'fixture-worker';exe.write_text('#!/bin/sh\necho partial\necho failed >&2\nexit 77\n');exe.chmod(0o755)
            with self.assertRaises(RuntimeError):suite.run_trial(exe,suite.tasks()[0],root)
            record=next(root.glob('*.json'));self.assertIn('"returncode": 77',record.read_text())
            self.assertEqual(next(root.glob('*.stdout.csv')).read_text(),'partial\n')
            exe.write_text('#!/usr/bin/env python3\nimport time\nprint("partial",flush=True)\ntime.sleep(2)\n')
            with self.assertRaises(subprocess.TimeoutExpired):suite.run_trial(exe,suite.tasks()[0],root,timeout=.2)
            self.assertIn('"status": "failed"',record.read_text())
            self.assertEqual(next(root.glob('*.stdout.csv')).read_text(),'partial\n')

if __name__=='__main__':unittest.main()
