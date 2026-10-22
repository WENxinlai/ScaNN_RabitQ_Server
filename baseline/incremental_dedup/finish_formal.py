"""Monitor the serial queue, then audit and render all final artifacts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from baseline.incremental_dedup.common import write_json, ROOT
from baseline.incremental_dedup.progress import update


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,required=True)
    a=p.parse_args(); state=a.run/'FINALIZATION.json'
    if state.exists():
        raise FileExistsError(state)
    write_json(state,dict(status='waiting_for_measurements'))
    try:
        while True:
            status=update(a.run)
            print(status['updated_utc'],status['current'],
                  f"configs {status['complete_configurations']}/{status['expected_configurations']}",
                  f"measured trials {status['completed_measured_trials']}/{status['expected_measured_trials']}",flush=True)
            if status['queue_status']=='failed':
                raise RuntimeError('Measurement queue failed; existing results preserved, no final report generated')
            if status['queue_status']=='complete':
                break
            time.sleep(30)
        write_json(state,dict(status='auditing_and_rendering'))
        subprocess.run([sys.executable,'-B','-m','baseline.incremental_dedup.report_formal','--run',str(a.run)],
                       check=True,cwd=ROOT)
        audit=json.loads((a.run/'FINAL_AUDIT.json').read_text()); assert audit['status']=='passed'
        write_json(state,dict(status='complete',configurations=audit['configurations'],trials=audit['trials']))
    except BaseException:
        write_json(state,dict(status='failed',traceback=traceback.format_exc())); raise


if __name__=='__main__':
    main()
