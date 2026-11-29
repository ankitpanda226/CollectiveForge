"""Collective benchmark scheduling, bandwidth and failure-evidence checks."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import benchmark_suite as suite

class SuiteTests(unittest.TestCase):
    def executable(self,root,exit_code=None,hang=False):
        path=root/'fake-collective'
        path.write_text('''#!/usr/bin/env python3
import os,sys,time
assert os.environ['NCCL_DEBUG']=='WARN'
assert 'NCCL_DEBUG_SUBSYS' not in os.environ and 'NCCL_DEBUG_LEVELS' not in os.environ
gpus,elements=map(int,sys.argv[1:3]);seed=int(sys.argv[sys.argv.index('--seed')+1]);order=int(sys.argv[sys.argv.index('--order')+1])
'''+("if seed==4002: print('intentional fixture failure',file=sys.stderr);sys.exit(%d)\n"%exit_code if exit_code else '')+('time.sleep(2)\n' if hang else '')+'''
print('backend,gpus,elements,payload_bytes,host_wall_ms,algorithm_gbps,bus_gbps,max_abs_error')
for position in range(2):
    backend=(position+order-1)%2;ms=(backend+1)*(seed-4000);bw=elements*4/(ms*1e6)
    print('%s,%d,%d,%d,%g,%.9g,%.9g,0'%(['nccl','host_staged'][backend],gpus,elements,elements*4,ms,bw,bw*2*(gpus-1)/gpus if backend==0 else 0))
''');path.chmod(0o755);return path

    def test_schedule_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'results';exe=self.executable(root)
            summary=suite.run_suite(exe,output,gpus=4,counts=(17,1003),iterations=3,warmups=1)
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'complete');self.assertEqual(manifest['completed_trials'],8)
            self.assertEqual(len(summary),4)
            self.assertEqual(len(list(csv.DictReader((output/'trials.csv').open()))),16)
            for count in (17,1003):
                self.assertEqual(sorted(t['order'] for t in manifest['tasks'] if t['elements']==count),[1,1,2,2])
            for row in summary:
                nccl=row['backend']=='nccl';self.assertEqual(row['median_ms'],2.5 if nccl else 5)
                self.assertEqual(row['p25_ms'],1.75 if nccl else 3.5)
                self.assertEqual(row['speedup_over_host_staged'],2 if nccl else 1)
                self.assertAlmostEqual(row['bus_gbps'],1.5*row['algorithm_gbps'] if nccl else 0)
            with self.assertRaises(FileExistsError):suite.run_suite(exe,output,counts=(17,))

    def test_failures_include_insufficient_gpu_exit(self):
        for code,hang in ((7,False),(77,False),(None,True)):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);output=root/'results'
                with self.assertRaises(RuntimeError):suite.run_suite(self.executable(root,code,hang),output,counts=(17,),timeout=.1 if hang else 5)
                manifest=json.loads((output/'manifest.json').read_text())
                self.assertEqual(manifest['status'],'failed');self.assertFalse((output/'summary.csv').exists())
                self.assertTrue(list((output/'raw').glob('*.json')))
                self.assertIn('timed out' if hang else 'exit %d'%code,manifest['error'])

    def test_bad_results(self):
        valid=','.join(suite.HEADER)+'\n'+'nccl,2,256,1024,1,0.001024,0.001024,0\n'+'host_staged,2,256,1024,2,0.000512,0,0\n'
        self.assertEqual(len(suite.parse_output(valid,2,256)),2)
        bad=[valid.replace('0.001024','99'),valid.replace(',1,0.001024',',nan,0.001024'),
             valid.replace('host_staged','nccl'),valid.replace(',1024,',',1025,'),valid.replace(',0.000512,0,',',0.000512,1,')]
        for text in bad:
            with self.assertRaises(ValueError):suite.parse_output(text,2,256)
        with self.assertRaises(ValueError):suite.run_suite('missing','unused',trials=3)
        with self.assertRaises(ValueError):suite.run_suite('missing','unused',counts=(17,17))

if __name__=='__main__':unittest.main()
