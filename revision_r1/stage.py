import sys, time
import rev_lib as R
t = time.time()
for s in sys.argv[1:]:
    if s == "v": R.stage_v()
    elif s == "u": R.stage_u()
    elif s == "lb": R.stage_labs("labs.csv", "lb")
    elif s == "lx": R.stage_labs("labs_extra.csv", "lx")
    elif s == "mp": R.stage_mp()
    else: getattr(R, "stage_" + s)()
    print(s, "%.0fs" % (time.time() - t), flush=True)
