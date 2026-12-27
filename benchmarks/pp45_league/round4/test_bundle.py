"""Reproduce the standalone single-thread Node pilot in a clean temporary directory."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from verify_risk import verify
from prepare import HERE, check, end_at, json, digest, read


def main():
    t=monotonic()
    end=end_at(35)
    pilot=HERE/"pilot"
    receipt=read(pilot/"receipt.json")
    with TemporaryDirectory(dir=HERE) as temp:
        wd=Path(temp)
        for name,key in (("jobs.json","digest"),("risk.cjs","file")):
            shutil.copyfile(pilot/name,wd/name)
            if digest(wd/name)!=receipt[key]:
                raise ValueError("pilot digest changed")
        def execute(key, rejection=None):
            check(end)
            r=subprocess.run(["node","--single-threaded","--v8-pool-size=1","risk.cjs","jobs.json",key,"1","1"],
                             cwd=wd,text=True,capture_output=True,timeout=min(9,end-monotonic()))
            if rejection:
                if not r.returncode or rejection not in r.stderr or any((wd/f).exists() for f in ("sample.json","receipt.json")):
                    raise ValueError("guard failed")
            elif r.returncode:
                raise ValueError("clean replay rejected")
        execute("0"*64,"Input checksum")
        (wd/"STOP").touch(exist_ok=False)
        execute(receipt["digest"],"Yield for resources")
        (wd/"STOP").unlink()
        execute(receipt["digest"])
        if (wd/"sample.json").read_bytes()!=(pilot/"sample.json").read_bytes():
            raise ValueError("reproduction failed")
        verify(wd,32)
        print(json.dumps(dict(wrong_input_rejected=True,local_stop_rejected=True,
                             byte_identical=True,seconds=monotonic()-t)))


if __name__=="__main__":
    main()
