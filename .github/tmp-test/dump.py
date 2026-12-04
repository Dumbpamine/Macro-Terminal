import sys, pickle
sys.path.insert(0, "pipeline")
sys.argv = ["run.py"]
import allocation as AL
orig = AL.run
def wrap(*a, **k):
    pickle.dump((a, k), open("/tmp/al_inputs.pkl", "wb"))
    return orig(*a, **k)
AL.run = wrap
import run
run.main()
