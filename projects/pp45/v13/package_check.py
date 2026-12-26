"""Rebuild and recheck the archived code, without depending on the worktree."""
import tempfile, subprocess,sys,os,json,hashlib,zipfile
from pathlib import Path

def main():
    path=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'outputs/pp45-v13.zip'
    with tempfile.TemporaryDirectory() as work,zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        root=Path(work).resolve()
        assert all((root/k).resolve().is_relative_to(root) for k in z.namelist())
        z.extractall(work)
        def read(name):return json.loads((root/name).read_bytes())
        def digest(name):return hashlib.sha256((root/name).read_bytes()).hexdigest()
        hashes=read('SHA256SUMS.json')
        assert set(z.namelist())==set(hashes)|{'SHA256SUMS.json'}
        assert all(digest(name)==h for name,h in hashes.items())
        env=os.environ.copy()
        env.pop('PYTHONPATH',None)
        for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
            env[k]='1'
        for cmd in ('v12.deep --build','unittest v13.test_response','v13.resources','v13.parity','v13.verify','side_v13.check'):
            print(cmd,flush=True)
            subprocess.run([sys.executable,'-B','-m',*cmd.split()],cwd=work,env=env,check=True,stdout=subprocess.DEVNULL)
        for name in ('v13_data/verified.json','v13_data/resources.json','v13_data/parity.json'):
            assert digest(name)==hashes[name],name
        print('Verified',len(hashes),hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':main()
