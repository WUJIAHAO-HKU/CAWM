"""Use the admitted numerical executor with unchanged full-model trainers."""
from pathlib import Path
import json,os,sys,runpy
D=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact')
P=B/'round11/qualified-QAT-owner-v112'
kind=sys.argv.pop(1)
source=sys.argv.pop(1)
os.environ['QAWM600_SCIENTIFIC_ENTRY']=source
tool=json.loads((B/'tools/private-native-compiler-v75/READY.json').read_text())
os.environ.update(CC=tool['CC'],CXX=tool['CXX'],CUDA_VISIBLE_DEVICES=sys.argv[sys.argv.index('--gpu')+1],
 TORCHINDUCTOR_CACHE_DIR=str(P/'inductor-cache'),TRITON_CACHE_DIR=str(P/'triton-cache'),
 TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.environ.pop('TORCH_COMPILE_DISABLE',None)
sys.path.insert(0,str(P))
from fused_tiny_qp_candidate_v76 import disable_triton_fp_fusion
disable_triton_fp_fusion()
backend='canonical-runtime-v23-synchronous-grasp' if kind=='float' else 'canonical-runtime-v44-multi-model'
wrapper=B/'round11'/backend/'run_canonical_backend.py'
entry=D/('train_full_joint.py' if kind=='float' else 'qat_numeric_entry.py')
sys.argv=[str(wrapper),str(entry),*sys.argv[1:]]
runpy.run_path(str(wrapper),run_name='__main__')
