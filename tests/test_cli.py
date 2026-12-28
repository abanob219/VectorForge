import json
from pathlib import Path
import subprocess
import tempfile
import unittest
BASE = Path(__file__).resolve().parents[1]
BIN = BASE / 'build/vectorforge'
class CLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=BASE/'build')
        self.index = Path(self.tmp.name)/'test.vfi'
        self.run_json('build', '--rows', '120', '--dims', '8', '--centroids', '6',
                      '--clusters', '3', '--metric', 'cosine', '--out', str(self.index))
    def tearDown(self):
        self.tmp.cleanup()
    def run_json(self,*args):
        p=subprocess.run([str(BIN),*args],capture_output=True,text=True,cwd=BASE,check=True)
        self.assertEqual(p.stderr,'')
        return json.loads(p.stdout)
    def fails(self,*args):
        p=subprocess.run([str(BIN),*args],capture_output=True,text=True,cwd=BASE)
        self.assertEqual(p.returncode,2)
        self.assertIn('VectorForge error:',p.stderr)
        self.assertEqual(p.stdout,'')
    def test_inspect(self):
        a=self.run_json('inspect','--index',str(self.index))
        self.assertEqual((a['rows'],a['dimension'],a['centroids'],a['metric']),(120,8,6,'cosine'))
    def test_self_search(self):
        r=self.run_json('query','--index',str(self.index),'--row','10','--exact','--k','5')
        self.assertEqual(r['hits'][0]['id'],10)
        self.assertLess(r['hits'][0]['distance'],1e-6)
    def test_exact_vs_all_probes(self):
        base=('query','--index',str(self.index),'--row','10','--tag','1','--k','10')
        self.assertEqual(self.run_json(*base,'--exact')['hits'],self.run_json(*base,'--probe','6')['hits'])
    def test_custom_vector(self):
        r=self.run_json('query','--index',str(self.index),'--vector','1,2,3,4,5,6,7,8','--probe','3','--k','5','--tag','3')
        self.assertTrue(all(x['tag']==3 for x in r['hits']))
        self.assertLessEqual(r['scored'],r['visited'])
    def test_validation(self):
        base=('query','--index',str(self.index))
        for opt in [('--row','999'),('--row','3','--probe','7'),('--row','3','--k','0'),('--vector','nan,1,2,3,4,5,6,7'),('--vector','1,2'),('--row','1','--vector','1,2'),('--row','1','--exact','--probe','2')]:
            self.fails(*base,*opt)
        self.fails('unknown')
    def test_corruption(self):
        b=bytearray(self.index.read_bytes());b[35]^=0xFF;self.index.write_bytes(b)
        self.fails('inspect','--index',str(self.index))
    def test_benchmark(self):
        r=self.run_json('benchmark','--rows','400','--dims','12','--centroids','8','--clusters','4','--queries','12','--k','5')
        self.assertTrue(r['synthetic']);self.assertEqual(len(r['workloads']),2)
        for w in r['workloads']:
            self.assertEqual(w['results'][0]['algorithm'],'exact')
            self.assertEqual(w['results'][-1]['recall_at_k'],1.0)
            self.assertEqual(w['results'][-1]['mean_visited'],400)
            self.assertTrue(all(0<=q['recall_at_k']<=1 for q in w['results']))
    def test_bad_build(self):
        self.fails('build','--out',str(self.index),'--rows','1000000000')
        self.fails('build','--out',str(self.index),'--dims','0')
        self.fails('build','--out',str(self.index),'--metric','bad')
        self.fails('build','--out',str(self.index),'--rows','1','--centroids','2')
if __name__=='__main__':
    unittest.main()
