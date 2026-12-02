"""Bind the fixed H1-complete milestone for full-model DEVELOPMENT only.

All observation gates, physics equations, neural modules and task endpoints
remain those used by v17. Only the scheduled checkpoint milestone changes.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
text = (HERE/'bind_intermediate_native_v17.py').read_text()
replacements = [
    ('H1=79', 'H1=100'),
    ('!=79', '!=100'),
    ('world_optimizer_steps=79', 'world_optimizer_steps=100'),
    ("'world_optimizer_steps':79", "'world_optimizer_steps':100"),
    ("['world_optimizer_steps']!=79", "['world_optimizer_steps']!=100"),
    ('79 H1', '100 H1'),
    ('intermediate-M0-transfer-v17', 'intermediate-M0-transfer-v18'),
    ('intermediate-M0-native-v17', 'intermediate-M0-native-v18'),
]
for old, new in replacements:
    text = text.replace(old, new)
compile(text, '<fixed-H1-complete-native-development-binding>', 'exec')
exec(compile(text, '<fixed-H1-complete-native-development-binding>', 'exec'))
