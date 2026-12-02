"""Reuse the repaired float numerical wrapper for every QAT teacher/student."""
from pathlib import Path
import os,sys,runpy,json
B=Path('/opt/qawm-contact');F=B/'round11/rigid-position600-v182'
P=B/'round11/qualified-QAT-owner-v112'
source=sys.argv.pop(1);os.environ['QAWM600_SCIENTIFIC_ENTRY']=source
compiler=json.loads((B/'tools/private-native-compiler-v75/READY.json').read_text())
os.environ.update(CC=compiler['CC'],CXX=compiler['CXX'],CUDA_VISIBLE_DEVICES=sys.argv[sys.argv.index('--gpu')+1],
    TORCHINDUCTOR_CACHE_DIR=str(P/'inductor-cache'),TRITON_CACHE_DIR=str(P/'triton-cache'),
    TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.environ.pop('TORCH_COMPILE_DISABLE',None)
sys.path.insert(0,str(P));sys.path.insert(0,str(F))
from fused_tiny_qp_candidate_v76 import disable_triton_fp_fusion
disable_triton_fp_fusion()
wrapper=B/'round11/canonical-runtime-v44-multi-model/run_canonical_backend.py'
sys.argv=[str(wrapper),str(F/'train_full_joint.py'),*sys.argv[1:]]
runpy.run_path(str(wrapper),run_name='__main__')
