"""Run the immutable canonical wrapper and actual QAT entry with qualified fusion."""
from pathlib import Path
import json,os,runpy,sys

D=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact')
tool=json.loads((B/'tools/private-native-compiler-v75/READY.json').read_text())
os.environ.update(CC=tool['CC'],CXX=tool['CXX'],CUDA_VISIBLE_DEVICES=sys.argv[sys.argv.index('--gpu')+1],
    TORCHINDUCTOR_CACHE_DIR=str(D/'inductor-cache'),TRITON_CACHE_DIR=str(D/'triton-cache'),
    TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.environ.pop('TORCH_COMPILE_DISABLE',None)
from fused_tiny_qp_candidate_v76 import disable_triton_fp_fusion
disable_triton_fp_fusion()
wrapper=B/'round11/canonical-runtime-v44-multi-model/run_canonical_backend.py'
sys.argv=[str(wrapper),str(D/'qualified_qat_entry_v108.py'),*sys.argv[1:]]
runpy.run_path(str(wrapper),run_name='__main__')
