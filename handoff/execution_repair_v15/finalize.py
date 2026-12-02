from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,stat,zipfile,shlex
from remote import connect,ROOT,PY
D=Path(__file__).resolve().parent;H=D.parent;P=H.parent/'qawm-contact-paper-cvpr2026'
readme='''QAWM v15 原生执行核验包
本包包含明确标记的合成权重、合成场景执行检查及失败记录。新回合不绑定此前设计成功率。
Task1 两次新建原生场景回放各12000步，状态与力逐列一致；稳定速度和角速度判据失败。
Task2 完整模型已加载，学习式分配器选择W8A8/H10/K16；首步geometry_valid=false，执行0步。
独立QAT探针执行35次CUDA INT8矩阵乘法，保存原始整数操作数和输出，逐元素复算一致。
3,202点检查确认新Task1与Task2 C++函数使用同一距离衰减近似力律。没有材料实测标定。

服务器目录：/root/qawm-execution-repair-v15-20261108
连接：ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
cd至上述目录后：
  python verify_execution.py --allow-incomplete  # 结构和已有计算复算
  python verify_execution.py                     # 完整链门槛，当前应返回1
  python task1_native_replay.py --output task1-new --compare task1-r1
  python native_chain.py --output task2-new --controls 300
Task1新场景是圆形包络几何、脚本插入、原生动态释放；不是历史Task1环境和学习策略的复现。
Task2保留完整模型与有效性检查，不绕过感知门槛。算子探针不计作闭环规划内核调用。
task1-r*/native_trace.npz的state列顺序和SI换算在各manifest.json，commands为夹指目标位姿。
task2-r5/policy-000-failed.pt.gz保存允许输入、随机状态、后验、分配器及异常，不存在虚构动作。
native_qat_operands.npz保存x/y为INT8、z为INT32；NATIVE_QAT_PROBE.json列出每个算子。

完整链尚未通过：Task2无执行动作和任务终点；旧设计汇总没有逐回合因果执行绑定。
最新版论文及交接文档在paper/和QAWM_Contact_Project_Handoff.docx；已有归档保持不变。
论文数据修订：排序反转率采用v13张量5.93%到0.98%；不同来源延时不再解释为共同速度收益。
'''
(D/'README_zh.txt').write_text(readme,encoding='utf8')
changed=['main.pdf','supplementary.pdf','sec/0_abstract.tex','sec/4_experiments.tex','sec/5_conclusion.tex','sec/appendix_v13.tex','sec/results_tables/two_task_design.tex']
for name in changed:
    for dest in [D/'paper'/name,H/'paper_snapshot'/name]:
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(P/name,dest)
shutil.copy2(H/'QAWM_Contact_Project_Handoff.docx',D/'QAWM_Contact_Project_Handoff.docx')
shutil.copy2(H/'paths.json',D/'paths.json')
files=[x for x in D.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'paper_before' not in x.parts and x.name not in ('handoff_before.docx','FILES.json','DELIVERY.json') and x.suffix!='.zip' and 'qa' not in x.parts]
manifest={x.relative_to(D).as_posix():dict(bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in files}
(D/'FILES.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
c=connect();s=c.open_sftp()
def mkdirs(p):
    try:s.stat(p)
    except IOError:mkdirs(str(Path(p).parent).replace('\\','/'));s.mkdir(p)
for f in files+[D/'FILES.json']:
    dest=ROOT+'/'+f.relative_to(D).as_posix();mkdirs(dest.rsplit('/',1)[0]);s.put(str(f),dest)
docroot='/opt/data/private/qawm_assembly/Mini/doc'
entry='\n\n## v15 2026-11-09 native execution check\n\n'+readme+'\n'
with s.open(docroot+'/EXECUTION_CHECK_V15_20261109.md','w') as f:f.write(entry)
try:
    with s.open(docroot+'/past_experiment.md') as f:old=f.read().decode('utf8')
except IOError:old='# Mini experiment history\n'
if '## v15 2026-11-09 native execution check' not in old:
    with s.open(docroot+'/past_experiment.md','w') as f:f.write(old+entry)
code="from pathlib import Path;import json,hashlib;p=Path("+repr(ROOT)+");d=json.loads((p/'FILES.json').read_text());bad=[n for n,v in d.items() if not (p/n).is_file() or hashlib.sha256((p/n).read_bytes()).hexdigest()!=v['sha256']];print(json.dumps({'checked':len(d),'mismatches':bad}));assert not bad"
_,o,e=c.exec_command(PY+' -c '+shlex.quote(code));out=o.read().decode();err=e.read().decode();status=o.channel.recv_exit_status()
assert status==0,(out,err)
receipt=dict(at=datetime.now(timezone.utc).isoformat(),remote=ROOT,verification=json.loads(out),full_chain_complete=False)
(D/'DELIVERY.json').write_text(json.dumps(receipt,indent=2))
s.put(str(D/'DELIVERY.json'),ROOT+'/DELIVERY.json');s.close();c.close()
bundle=H/'QAWM_v15_execution_update.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for p in files+[D/'FILES.json',D/'DELIVERY.json']:z.write(p,p.relative_to(D))
with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
(H/'LATEST_HANDOFF.txt').write_text('最新增量归档：'+str(bundle)+'\n最新交接文档：'+str(H/'QAWM_Contact_Project_Handoff.docx')+'\n服务器：'+ROOT+'\n完整原生闭环链尚未通过，见 EXECUTION_VALIDATION.json。\n',encoding='utf8')
print(json.dumps(receipt));print('Incremental bundle bytes:',bundle.stat().st_size)
