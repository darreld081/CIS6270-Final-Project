"""Wait for native benchmark/download completion, then run property benchmarks."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from native import ROOT,save

HERE=Path(__file__).resolve().parent
NATIVE=ROOT/'runs/peptide_common_native'
ASSETS=ROOT/'runs/pep_assets'
PROPERTY=ROOT/'runs/peptide_common_properties'
STATUS=ROOT/'experiments/pepDFM/common_coupling/followup_status.json'


def state(status,**extra):
    save(STATUS,dict(status=status,native_run=str(NATIVE.relative_to(ROOT)),property_run=str(PROPERTY.relative_to(ROOT)),
         scope=['residue_and_motif_completion','original_five_objective_demo_target_with_matched_block_ablations'],**extra))


def wait_for(path,field,value,log=None):
    while True:
        if path.exists() and json.loads(path.read_text()).get(field)==value:return
        if log and log.exists() and 'Traceback (most recent call last)' in log.read_text()[-12000:]:
            raise RuntimeError('Dependency failed; inspect '+str(log))
        time.sleep(30)


def main():
    if json.loads((ROOT/'runs/common_coupling_full/progress.json').read_text())['status']!='complete':
        raise RuntimeError('DNA suite is incomplete')
    try:
        state('native_running_property_queued')
        wait_for(NATIVE/'progress.json','status','complete',NATIVE/'run.log')
        subprocess.run([sys.executable,str(HERE/'export_results.py'),'--run',str(NATIVE),'--out',str(ROOT/'results/peptide_common_coupling/native')],check=True)
        state('native_complete_waiting_for_property_downloads')
        required=['best_model_hemolysis.json','best_model_nonfouling.json','best_model_solubility.json',
                  'best_model_half_life.pth','binding_affinity_unpooled.pt']
        while not (ASSETS/'property_download_manifest.json').exists():
            # A separate affinity download may finish before the sequential
            # downloader writes its manifest. Reconcile verified local files.
            if all((ASSETS/'MOG-DFM/classifier_ckpt'/name).exists() for name in required):
                subprocess.run([sys.executable,str(HERE/'download_assets.py')],cwd=ROOT,check=True)
                break
            log=ASSETS/'property_download.log'
            if log.exists() and 'Traceback (most recent call last)' in log.read_text()[-12000:]:
                subprocess.run([sys.executable,'-u',str(HERE/'download_assets.py')],cwd=ROOT,check=True)
            else:
                time.sleep(30)
        state('property_running_native_complete')
        PROPERTY.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,USE_TF='0',MPLCONFIGDIR='/tmp/jojo-mpl',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        with (PROPERTY/'run.log').open('a') as output:
            subprocess.run([sys.executable,'-u',str(HERE/'run_property_benchmark.py'),'--device','cuda','--out',str(PROPERTY)],
                           cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,str(HERE/'export_results.py'),'--run',str(PROPERTY),'--out',str(ROOT/'results/peptide_common_coupling/properties')],env=env,check=True)
        state('complete')
    except Exception as exc:
        state('failed',error=type(exc).__name__,message=str(exc))
        raise


if __name__=='__main__':main()
