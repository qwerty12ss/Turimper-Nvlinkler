"""One-gate rerun for the measured P6 error-rate regime."""
from pathlib import Path
import sys
import bench
if __name__=='__main__':
    sys.argv[1:]=['--test','11','--profile11','local','--output',str(Path(__file__).parent/'results-local'),'--rounds','19']
    bench.main()
