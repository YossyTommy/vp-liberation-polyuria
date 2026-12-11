import sys, time
import rev_eicu_lib as E
t = time.time()
for s in sys.argv[1:]:
    getattr(E, "stage_" + s)(); print(s, "%.0fs" % (time.time() - t), flush=True)
