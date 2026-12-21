"""Analytical and archived checks and development checks through Z04."""
import argparse
from .common import Path, start, check


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['run'])
    p.add_argument('--id',choices=['Z01','Z02','Z03','Z04'],required=True)
    for flag in ('config','matrix','out','fixtures','archive','expected'):
        p.add_argument('--'+flag,type=Path,required=flag in ('config','matrix','out'))
    args=p.parse_args()
    if args.id=='Z01':
        check(args.fixtures and not args.archive and not args.expected,'Z01 fixtures only')
        from .analytic import run
    elif args.id=='Z03':
        check(args.fixtures and not args.archive and not args.expected,'Z03 fixtures only')
        from .z03 import run
    elif args.id=='Z04':
        check(not (args.archive or args.fixtures or args.expected),'dev inputs generated from protocol only')
        from .z04 import run
    else:
        check(args.archive and args.expected and not args.fixtures,'Z02 archive and audit paths')
        from .replay import run
    run(args,start(args))


if __name__=='__main__':
    main()
