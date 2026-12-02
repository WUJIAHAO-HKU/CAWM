import json,hashlib
from pathlib import Path
B=Path('/root/blockdata/qawm-contact-task2/opt/qawm-contact'); dev=B/'round8/diagnostic-native-package-task2-dev-v1'; p=dev/'native_bridge.py'; s=p.read_text();
repls=[("        from isaaclab.app import AppLauncher\n","        print('[bridge] before AppLauncher',flush=True)\n        from isaaclab.app import AppLauncher\n"),("        self.app=AppLauncher({'headless':True,'enable_cameras':True,'device':'cuda:0','kit_args':kit})\n","        self.app=AppLauncher({'headless':True,'enable_cameras':True,'device':'cuda:0','kit_args':kit})\n        print('[bridge] AppLauncher ready',flush=True)\n"),("            self.env=ArmBallEnv(cfg)\n","            print('[bridge] before ArmBallEnv',flush=True)\n            self.env=ArmBallEnv(cfg)\n            print('[bridge] ArmBallEnv ready',flush=True)\n"),("            audit=apply_proxy(self.env,root/'declared-native-proxy.json',self.output/'runtime-proxy-audit.json')\n","            print('[bridge] before proxy',flush=True)\n            audit=apply_proxy(self.env,root/'declared-native-proxy.json',self.output/'runtime-proxy-audit.json')\n            print('[bridge] proxy ready',flush=True)\n"),("            self.adapter=NativeArmObservationAdapter(NativeCubeModelConfig(**plan['_model_config']),episode_steps=plan['decisions'])\n","            print('[bridge] before adapter',flush=True)\n            self.adapter=NativeArmObservationAdapter(NativeCubeModelConfig(**plan['_model_config']),episode_steps=plan['decisions'])\n            print('[bridge] adapter ready',flush=True)\n")]
for a,b in repls:
 if a not in s: print('missing',a[:40])
 s=s.replace(a,b)
p.write_text(s)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=dev/'source-manifest.json';d=json.loads(m.read_text());d['files']['native_bridge.py']=sha(p);m.write_text(json.dumps(d,indent=2)+'\n');mh=sha(m)
pp=B/'round9/task2-nonrealtime-execution-v3/task2-dev-plan-v2.json';plan=json.loads(pp.read_text());plan['development_source']={'path':str(dev),'sha256':mh};plan['package']={'path':str(dev),'sha256':mh};plan['native_bridge']={'path':str(p),'sha256':sha(p)};pp.write_text(json.dumps(plan,indent=2)+'\n');print(mh,sha(p))
PY
