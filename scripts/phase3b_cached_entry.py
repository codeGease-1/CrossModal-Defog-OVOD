"""Run existing training entries with byte-verified image reads and Val clocks."""
import argparse
import functools
import json
from pathlib import Path
import sys
import time

from pphd.data import RICE, SateHaze1k


def activate_cache(index_path):
    index = json.loads(index_path.read_text())
    locations = {source: Path(row["cache"]) for source,row in index.items()}
    assert len(locations) in (800,1564)
    assert all(path.is_file() and path.stat().st_size==index[source]["bytes"]
               for source,path in locations.items())
    for data_cls in (RICE,SateHaze1k):
        read = data_cls._read_rgb

        def cached(path, read=read):
            return read(locations.get(str(path),path))

        data_cls._read_rgb = staticmethod(cached)
    print(json.dumps({"verified_train_val_cache":len(locations)}),flush=True)


def time_validation(module, names):
    for name in names:
        fn = getattr(module,name)

        @functools.wraps(fn)
        def measured(*args, fn=fn, **kwargs):
            start = time.perf_counter()
            result=fn(*args, **kwargs)
            print(json.dumps({"phase3b_val_seconds":time.perf_counter()-start}),flush=True)
            return result

        setattr(module,name,measured)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("kind",choices=("calibrate","pphd","baseline"))
    parser.add_argument("args",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    activate_cache(args.cache)
    if args.kind=="calibrate":
        from scripts import calibrate_gate2_fusion as entry
    elif args.kind=="pphd":
        from pphd.engine import trainer as entry
        time_validation(entry,("evaluate_student","evaluate_teachers"))
    else:
        from scripts import train_sota_baselines as entry
        time_validation(entry,("evaluate",))
    sys.argv=[sys.argv[0],*args.args]
    entry.main()


if __name__=="__main__":
    main()
