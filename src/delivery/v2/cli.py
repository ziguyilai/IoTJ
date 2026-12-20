"""V1 only. Refuse tasks outside the approved first round."""
import argparse
from .common import Path, start, check


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['run'])
    p.add_argument('--id',choices=['Z01','Z02'],required=True)
    for flag in ('config','matrix','out','fixtures','archive','expected'):
        p.add_argument('--'+flag,type=Path,required=flag in ('config','matrix','out'))
    args=p.parse_args()
    if args.id=='Z01':
        check(args.fixtures and not args.archive and not args.expected,'Z01 fixtures only')
        from .analytic import run
    else:
        check(args.archive and args.expected and not args.fixtures,'Z02 archive and audit paths')
        from .replay import run
    run(args,start(args))


if __name__=='__main__':
    main()
