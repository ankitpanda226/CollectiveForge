from pathlib import Path
import copy,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from timeline_suite import analyze,intervals_overlap
from distributed_suite import validate

class CompletionContracts(unittest.TestCase):
    def test_trace_evidence(self):
        events=[]
        for device in (0,1):
            for start in (0,10):
                for name,time in (('ncclDevKernel',start),('independent_compute',start+2)):
                    events.append(dict(cat='kernel',ph='X',name=name,ts=time,dur=4,args=dict(device=device)))
        result=analyze(dict(traceEvents=events),'concurrent')
        self.assertEqual([r['overlap_us'] for r in result],[4,4])
        with self.assertRaises(ValueError):analyze(dict(traceEvents=events),'serial')
        serial=copy.deepcopy(events)
        for event in serial:
            if 'independent_compute' in event['name']:event['ts']+=2
        self.assertTrue(all(not r['overlap_observed'] for r in analyze(dict(traceEvents=serial),'serial')))
        with self.assertRaises(ValueError):analyze(dict(traceEvents=[]),'concurrent')
        self.assertEqual(intervals_overlap([(0,10)],[(0,5),(3,7)]),7)

    def test_rank_identity_and_assignment(self):
        records=[dict(rank=r,world=4,elements=17,seed=8101,iterations=20,warmups=5,host='node'+str(r//2),
            uuid=f'{r:032x}',nccl_version=22903,header_version=22903,device='Tesla T4',host_wall_ms=r+1.,max_abs_error=0.) for r in range(4)]
        row=validate(records,4,17,8101);self.assertEqual(row['max_rank_mean_ms'],4.)
        for key,value in (('host','node1'),('uuid',records[1]['uuid']),('rank',1),('max_abs_error',float('nan'))):
            bad=copy.deepcopy(records);bad[0][key]=value
            with self.assertRaises(ValueError):validate(bad,4,17,8101)

if __name__=='__main__':unittest.main()
