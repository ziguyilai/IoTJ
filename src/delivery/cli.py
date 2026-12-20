from argparse import ArgumentParser
from pathlib import Path
from .io import PROTO,MATRIX,validate,read,check,BASE,sha

def main():
    parser=ArgumentParser()
    parser.add_argument('action',choices=['validate','run','summarize'])
    parser.add_argument('--config',default=PROTO)
    parser.add_argument('--matrix',default=MATRIX)
    parser.add_argument('--id',choices=['E00','E01','E02'])
    parser.add_argument('--root',type=int)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--run',type=Path)
    opts=parser.parse_args()
    for line in (BASE/'subset.sha256').read_text().splitlines():
        h,f=line.split('  ',1)
        check(sha(BASE/f)==h,'changed '+f)
    p,e=validate(read(opts.config),read(opts.matrix),opts.root)
    if opts.action=='validate':
        print(p['protocol'],[r['id'] for r in e['runs']])
    elif opts.action=='run':
        check(opts.id and opts.out and opts.root,'missing parameters')
        if opts.id=='E02':
            from .e02 import run
        elif opts.id=='E01':
            from .e01 import run
        else:
            from .evaluation import run
        run(p,e,opts.root,opts.out)
    else:
        print(read(opts.run/'summary.json'))

if __name__=='__main__':
    main()
