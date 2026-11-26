import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
E5_FIRST, E5_LAST = 4, 4


def main():
    from pinpoint.loops import layer_subset_loops as DQ
    orig = DQ.dense_ids_of

    def patched(arm, ids):
        s = sorted(ids)
        if arm == "P2":
            return s[:E5_FIRST]
        if arm == "P1":
            return s[-E5_LAST:]
        return orig(arm, ids)

    DQ.dense_ids_of = patched
    from pinpoint.runners import layer_subset_dense_run
    arm = sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else ""
    if arm not in ("P1", "P2"):
        print("replication_layer_run: --arm must be P1 or P2", file=sys.stderr)
        return 2
    print(f"[p3_e5] arm {arm}: dense layers = {'first 4' if arm == 'P2' else 'last 4'} full-attention layers", flush=True)
    layer_subset_dense_run.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
