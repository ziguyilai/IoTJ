from argparse import ArgumentParser
from .io import PROTO,MATRIX,validate,read

def main():
    parser=ArgumentParser()
    parser.add_argument('action',choices=['validate'])
    parser.add_argument('--config',default=PROTO)
    parser.add_argument('--matrix',default=MATRIX)
    opts=parser.parse_args()
    p,e=validate(read(opts.config),read(opts.matrix))
    print(p['protocol'],[r['id'] for r in e['runs']])

if __name__=='__main__':
    main()
