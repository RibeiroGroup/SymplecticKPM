"""Run with PYTHONPATH=src python -m catalog list/find/rebuild."""

import argparse
import json

from . import Catalog


def main():
    parser = argparse.ArgumentParser(description="Find WCO6 results by saved configuration.")
    parser.add_argument("command", choices=("list", "find", "rebuild"))
    parser.add_argument("--root", default="SYMP_KPM_PRODUCTION_DATA/datadump", help="Result directory (searched recursively).")
    parser.add_argument("--study")
    parser.add_argument("--label")
    parser.add_argument("--observable", choices=("ldos", "ipr"))
    parser.add_argument("--method")
    parser.add_argument("--moments", type=int)
    parser.add_argument("--nvecs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--nufft-eps", type=float)
    parser.add_argument("--id")
    parser.add_argument("--where", action="append", default=[], metavar="KEY=VALUE",
                        help="Additional exact filter; VALUE is JSON or a plain string (repeatable).")
    parser.add_argument("--json", action="store_true", help="Print complete matching metadata as JSON.")
    args = parser.parse_args()
    catalog = Catalog(args.root)
    if args.command == "rebuild":
        print(json.dumps(catalog.rebuild(), indent=2))
        return
    filters = {key: value for key, value in vars(args).items()
               if key not in {"command", "root", "where", "json"} and value is not None}
    for item in args.where:
        key, separator, value = item.partition("=")
        if not separator or not key:
            parser.error("--where requires KEY=VALUE")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        filters[key] = value
    records = catalog.find(**filters)
    if args.json:
        print(json.dumps(records, indent=2))
        return
    print("observable\tmoments\tnvecs\tseed\tnufft_eps\tstudy\tlabel\tpath")
    for record in records:
        values = {**record["config"], **record}
        print("\t".join(str(values.get(key, "-")) for key in (
            "observable", "moments", "nvecs", "seed", "nufft_eps", "study", "label", "path"
        )))
    print(f"{len(records)} result(s)")


if __name__ == "__main__":
    main()
