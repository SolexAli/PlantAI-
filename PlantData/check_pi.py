"""
First-run check for PI on the work laptop. Changes nothing unless you pass --save.

    python PlantData/check_pi.py                     # the checklist: Python, pythonnet, PIconnect, AF SDK, servers, connect, read
    python PlantData/check_pi.py --tag SOME.TAG      # also read the last hour of this tag
    python PlantData/check_pi.py --server NAME       # test another PI server than the default
    python PlantData/check_pi.py --save              # if it all works: write PlantData/config.local.yaml (source: pi + server)

setup_work.cmd (in the repo folder) installs what is missing and then runs this.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasource import pi_check, save_local  # noqa: E402

MARK = {True: "[ OK ]", False: "[FAIL]", None: "[ -- ]"}


def show(items):
    for c in items:
        print(f"  {MARK[c['ok']]} {c['label']}: {c['detail']}")
        if c.get("fix"):
            print(f"         -> {c['fix']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="PI Data Archive server to test (default: this PC's default PI server)")
    ap.add_argument("--tag", help="a tag to read (default: the first tag the server returns)")
    ap.add_argument("--save", action="store_true", help="write the working settings into PlantData/config.local.yaml")
    args = ap.parse_args()

    print("\nPlantChat - PI check\n\n1. This PC")
    env = pi_check.environment()
    show(env)
    if any(c["ok"] is False for c in env):
        print("\nFix the [FAIL] lines above, then run this again. Until then PlantChat uses the demo data.")
        return 1

    print("\n2. Servers this PC knows (from the AF SDK)")
    found = pi_check.servers()
    pi, af = found["pi"], found["af"]
    print(f"  PI Data Archive: {', '.join(pi['servers']) or 'none'}   (default: {pi.get('default') or 'none'})")
    for s in af["systems"]:
        dbs = ", ".join(s["databases"]) or s.get("error", "none")
        print(f"  AF server {s['name']}{' (default)' if s['name'] == af.get('default') else ''}: databases {dbs}")

    print("\n3. Connect and read")
    checks, src = pi_check.connection(server=args.server, tag=args.tag)
    show(checks)
    ok = src is not None and all(c["ok"] is not False for c in checks)
    if not ok:
        print("\nPI is not working yet; PlantChat will use the demo data until it does.")
        return 1
    print(f"\nPI works. PlantChat (source: auto) will connect to {src.server_name} by itself.")
    if args.save:
        path = save_local({"source": "pi", "pi": {"server": src.server_name}})
        print(f"Saved source: pi and server {src.server_name} to {path}")
    else:
        print("To always use PI (never the demo data), run again with --save, or pick it on PlantChat's Data source page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
