"""Keep the measured RGB/exact inference package for the actual v19 teacher."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'bind_completed_native_v10.py').read_text()
text=text.replace('matched-M0-transfer-v10','matched-M0-transfer-v11').replace('matched-M0-native-v10','matched-M0-native-v11')
exec(compile(text,'<completed-teacher-unchanged-RGB-and-exact-inference>','exec'))
