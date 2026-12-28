"""Validate, execute and summarize the V31-only development smoke."""
from argparse import ArgumentParser
from pathlib import Path
import csv,json
from .run import run,validate,summarize_rows,table


def main():
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True,dest='command')
    sub.add_parser('validate').add_argument('--config',required=True,type=Path)
    launch=sub.add_parser('run')
    launch.add_argument('--stage',required=True,choices=['V31'])
    launch.add_argument('--config',required=True,type=Path)
    launch.add_argument('--out',required=True,type=Path)
    sub.add_parser('summarize').add_argument('--run',required=True,type=Path)
    args=parser.parse_args()
    if args.command=='summarize':
        with (args.run/'runs.csv').open(encoding='utf-8') as f: expected=summarize_rows(list(csv.DictReader(f)))
        out=args.run/'summary.recomputed.csv'
        table(out,expected)
        if (args.run/'summary.csv').read_bytes()!=out.read_bytes():
            raise ValueError('summary differs')
        print('SUMMARY OK',len(expected))
    else:
        orig=args.config.read_bytes()
        config=json.loads(orig)
        validate(config)
        if args.command=='validate':
            print('VALIDATE OK V31')
        else:
            run(config,orig,args.out)


if __name__=='__main__':
    main()
