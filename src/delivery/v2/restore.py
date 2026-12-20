"""Z00: run the archived repository, never the new test suite."""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from .common import Path, CFG, MATRIX, check, cmd, finish, sha, start


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.id,args.config,args.matrix='Z00',CFG,MATRIX
    state=start(args)
    old=state[0]['legacy']
    src=args.archive
    bundle=src/'10_archive/IoTJ_v1/S3/IoTJ-s3-final.bundle'
    refs=(src/'index/git_refs.txt').read_text().splitlines()
    expected=[s for s in refs if ' refs/tags/' in s]
    check(len(expected)==10,'need 5 annotated tags')
    with tempfile.TemporaryDirectory() as folder:
        def run(file,*argv):
            env=dict(os.environ,PYTHONPATH=str(Path(folder)/'src'))
            env.pop('PYTEST_ADDOPTS',None)
            result=subprocess.run(argv,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,env=env)
            text=result.stdout.replace(folder,'<clone>').replace(str(src),'<archive>')
            (args.out/file).write_text(text)
            result.check_returncode()
            return text.strip()
        run('clone.log','git','clone','--branch','codex/s3-pilot',str(bundle.resolve()),'.')
        run('fsck.log','git','fsck','--full','--strict')
        run('bundle.log','git','bundle','verify',str(bundle.resolve()))
        check(run('head.txt','git','rev-parse','HEAD')==old['head'],'HEAD')
        check(run('refs.txt','git','show-ref','--tags','-d').splitlines()==expected,'tags')
        check(cmd('git','rev-list','-n','1',old['tag'],cwd=folder)=='703542a329072186d3b5f26e36b9eb36029ded08','tag target')
        check(sha(Path(folder)/'requirements.lock')==sha('requirements.lock'),'lock')
        run('source-diff.log','git','diff','--exit-code',old['E02'],'HEAD','--','src','configs','requirements.lock','tests')
        run('subset.log','sha256sum','-c','subset.sha256')
        run('branch.log','git','status','-sb')
        check(not run('before.log','git','status','--porcelain'),'before')
        run('legacy-validate.log',sys.executable,'-m','delivery.cli','validate')
        run('collect.log',sys.executable,'-m','pytest','--collect-only','-q')
        log=run('legacy-pytest.log',sys.executable,'-m','pytest','-q','-ra')
        check(not run('after.log','git','status','--porcelain'),'after')
        count=int(re.search(r'(\d+) passed',log)[1])
    finish(args,state,dict(passed=count==55,tests=count,head=old['head'],tags=len(expected)//2,
           clean=True,legacy_code_unchanged=True),dict(refs={'bundle':sha(bundle),'refs':sha(src/'index/git_refs.txt')}))


if __name__=='__main__':
    main()
