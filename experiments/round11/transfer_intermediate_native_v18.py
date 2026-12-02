"""Transfer the fixed H1-complete milestone; keep final-teacher automation live."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
text = (HERE/'transfer_intermediate_native_v17.py').read_text()
text = text.replace('formal-M0-v16-progress-receipt-v1', 'H1-complete-native-replay-v18')
text = text.replace('34e63cc00ee699a80f97d816443060e39d0186c7afc2ca987618731f93542f00',
    'a33600858276a8115fa02cf41f4d34c1e952d9ac60df3934a123874d5335872a')
text = text.replace('H1=79', 'H1=100').replace('H1=79,H5=0', 'H1=100,H5=0')
text = text.replace('V17', 'V18').replace('-v17', '-v18')
text = text.replace("'bind_intermediate_native_v17.py',",
    "'bind_intermediate_native_v17.py','bind_intermediate_native_v18.py',")
text = text.replace('"$O/bind_intermediate_native_v17.py"',
    '"$O/bind_intermediate_native_v18.py"')
compile(text, '<fixed-H1-milestone-native-transfer>', 'exec')
exec(compile(text, '<fixed-H1-milestone-native-transfer>', 'exec'))
