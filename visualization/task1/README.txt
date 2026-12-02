QAWM-Contact Task 1：真实推理记录的三视频后处理工具
版本：2026-11-11

一、交付内容与运行方式

task1_visualize.py 是唯一的渲染命令入口。输入真实评估过程保存的数据，输出：
01_contact_belief.mp4：双视角 RGB、接触信念图、循环隐藏状态。
02_candidate_futures.mp4：双视角 RGB、轴/工具的候选预测轨迹、可行性和分数。
03_budget_precision.mp4：双视角 RGB、实际精度/H/K、效用向量（如有），以及
FP16/W8A8 相对同权重 FP32 的匹配输入隐藏状态误差。
均为 1920x1080，默认 30 fps。布局沿用旧三视频的风格，节点改为轴与接触界面。

Windows / Linux（建议用评估环境之外的 CPU Python 环境进行后处理）：
  python -m pip install -r requirements.txt
  python task1_visualize.py validate --input /path/to/task1_run
  python task1_visualize.py render --input /path/to/task1_run --output /path/to/new_videos

output 必须是不存在的新目录，且位于输入目录之外；脚本不会覆盖录制或旧视频。
imageio-ffmpeg 的常用平台 wheel 包含 ffmpeg；离线安装需先下载相应平台依赖。
如环境已安装其他 OpenCV 发行包，应沿用现有环境，不要叠加多个 cv2 发行包。

先生成短预览：
  python task1_visualize.py render --input /path/to/task1_run --output /path/to/preview --max-frames 30
调整播放速度，不改仿真时间：
  python task1_visualize.py render --input /path/to/task1_run --output /path/to/videos_slow --playback-speed 0.5

真实时间默认原样显示。旧视频的 38.8→19.4 是显示比例修改，不应当套用为新实验的
实际耗时。如确有展示需要，可设置 --display-time-scale 0.5；此时仍保留 sim t 原值，
另显示 display 时间及倍率，预测时长继续用真实秒。播放速度与显示时间倍率相互独立。

二、如何接入 Task 1 主模型

integration_example.py 给出可直接导入的记录钩子；它不启动模型或替换控制器。
同学在自己的 Task 1 评估循环中，将真实字段显式传给 record_after_dispatch。
recording_helpers.py 提供 tensor→JSON 转换、候选路径打包、匹配精度探针打包函数。
这些函数接受 NumPy 数组或 PyTorch tensor，自动 detach/cpu，不改变模型输出。

最重要的接入点：
1. 同一帧的两路 RGB、各自 K 和 optical camera_to_world，以及真实 sim time。
2. 主模型更新后的 hidden、真实接触边输出，以及对应的估计节点位置。
3. 实际规划最终迭代的 [K,H,3] 轴/工具世界坐标预测、分数、有效性和选择索引。
4. 实际分配器选中的 precision/H/K；固定配置就写 fixed_config，不能写 learned_allocator。
5. 实际发给执行器的动作。MPPI 加权动作可能不等于最高分候选，二者不要混淆。
6. 如要第三条视频的误差热图，另保存相同权重、相同隐藏状态/节点/动作输入下的
   FP32、FP16、W8A8 输出。它们是诊断探针，不是重新选择或改写实际执行动作。

必须在现有 CUDA 同步计时区间之外进行 GPU→CPU、截图和文件写入，否则会污染
推理延迟。日志本身会增加墙钟耗时，不能将带日志与不带日志的墙钟直接比较。
本工具不主动测量模型延迟、不运行优化器、不修改动作、不启动物理仿真。
如补测精度探针，要单独安排，不与正式时延测量混在一起；不要为了画图把 FP32
输出简单转为 FP16/INT8，必须使用真实执行的对应精度算子输出并如实记录后端。

旧 design.py / film.py 写死了方块、帧数、录制长度与部分预算显示逻辑；本工具不
导入这些脚本。当前查到的 v16/task1-final-r1 是原生物理释放测试，只有物理轨迹，
并不包含这三视频所需的完整主模型推理张量，不能直接把它当作本工具的模型输入。
本工具针对同学新跑的 Task 1 主模型测试。具体 evaluator 的属性名由接入者映射；
integration_example.py 的参数名是明确的数据接口，不是声称现有 Task 1 类已具备
同名成员。若模型不输出某类张量，应报告缺项，不能用物理真值冒充模型预测。

三、输入目录（标准 JSON/PNG，无需加载 pickle/PT）

task1_run/
  metadata.json
  frames.jsonl
  events.jsonl
  frames/000000_0.png, 000000_1.png, ...

metadata.json 必填：
  schema_version: 1
  task: "Task1"
  run_id: 本次回合唯一名称
  data_origin: "model_inference"（测试夹具只能写 "test_fixture"）
  checkpoint_sha256: 实际模型 checkpoint 文件 SHA256（64位十六进制）
  position_unit: "m"
  camera_convention: "opencv_c2w"
  view_names: ["Global RGB", "Wrist RGB"]
如记录 latency_ms / peak_memory_mib，还需分别填 latency_ms_scope / peak_memory_mib_scope。

frames.jsonl 每行：
  frame_id: 唯一非负整数
  t_s: 严格递增的仿真秒数
  rgb: [相对路径0, 相对路径1]
  cameras: 两个字典，各含 K[3,3]、camera_to_world[4,4]

坐标约定：所有点为同一世界坐标系的米；相机为 OpenCV optical 的 +X右、+Y下、
+Z前，c2w 将相机坐标变到世界坐标。投影采用 (P_world-t) @ R 后乘 K。
Isaac/USD/OpenGL 相机原始坐标通常不能直接用：若确认为 +X右、+Y上、-Z前，
应使用 C2W_optical = C2W_opengl @ diag(1,-1,-1,1)。先用实际标定点验证，不能
仅凭画面好看去镜像/交换轴。若图像缩放/裁剪，要同步修改 K；脚本自身 letterbox
保留图像比例并对投影做一致变换。RGB 数据是 [2,H,W,3]、uint8 0..255；示例钩子
接受 [2,3,H,W] 再转换。不要把归一化网络图像直接当 uint8 帧传入。

events.jsonl 每行是一个记录事件：
  frame_id: 此次推理实际使用的观测帧
  t_s: 推理锚点仿真时间，不早于该帧
  available_t_s: 输出可用时的仿真时间，>=t_s；同步暂停物理的推理可等于 t_s
  executed_action: 实际发送的动作向量（显式选择单环境，保留原动作单位）
  belief / rollout / budget / probe: 下述一个或多个字典
事件按 available_t_s 非递减排序。最后补录 terminal RGB，确保能覆盖最后可用事件。
如果原始帧或事件频率不同，脚本只使用当前时间之前的帧/输出，不偷看后续预测。
各组件独立保留最近一次记录，并显示 record t 与 age；不会对分数/路径插值。

belief：
  hidden: [C] 原始隐藏状态，图中整段视频使用同一对称色标
  node_names: 如 ["Shaft","Left jaw","Right jaw","Receiver"]；节点0为操作对象
  edges: [{"source":0,"target":1,"value":真实数值}, ...]
  value_kind: "score" 或确实为概率时的 "probability"
  node_positions_m: 可选 [N,3] 模型估计位置，用于 RGB 上投影边
边值须在[0,1]。若模型输出 logits，请明确应用其定义的 sigmoid/softmax 后记录，
不要把任意归一化的特征称为接触概率。没有空间节点估计时省略 positions，保留图面板。
模拟器真值可单独存作诊断，但不能填进这些模型预测字段。

rollout：
  object_paths_m: [K,H,3] 未来步，不能包含初始点
  object_start_m: [3] 起始估计位置
  tool_paths_m / tool_start_m: 可选，形状同上
  scores: [K]，无效候选的无穷分数改为 null；有效候选必须有限
  feasible: [K] bool
  selected_index: 实际日志索引；没有选中候选则 -1
  score_direction: "max" 或 "min"
  prediction_dt_s: 真实预测步长
  weighted_object_path_m / weighted_feasible: 可选 MPPI 加权轨迹 [H,3] 及有效性
  candidate_actions: 可选 [K,H,A]，建议保留供核对
工具只描绘实存路径，不从执行后的真值轨迹截片伪造候选预测。

budget：
  precision: 实际配置名，如 FP32/FP16/W8A8
  H / K: 正整数，和同事件 rollout 的维度相同
  source: learned_allocator / fixed_config / other_recorded
  latency_ms / peak_memory_mib: 可选，未测时省略或 null，不能填 0 代替未知
  utilities: 可选 [M] 真实效用向量
  configs: 同长度 [{"precision":"FP16","H":5,"K":16}, ...]
  feasible: [M] bool
  selected_config: 实际选中项索引，必须与实际 precision/H/K 一致
效用排序只用于展示，不重新决定执行配置。不要求选项数是36。

probe：
  hidden: {"FP32":[A,C],"FP16":[A,C],"W8A8":[A,C]}
  input_sha256: 同一冻结输入组的 hash，可由 matched_precision_probe 自动生成
  weights_sha256: 同一权重文件 hash，必须等于 metadata 的 checkpoint_sha256
  backends: {"FP16":实际后端描述,"W8A8":实际后端描述}
热图由真实差值计算；隐藏通道多时仅按相邻通道分组取均值，动作行不补造。
同一误差色标覆盖两精度及全视频，MAE 保留原始未截断数值。fake quantization
必须按真实后端命名，不代表已经执行原生 INT8。探针可比性由采集端保证，文件
校验只能验证声明与格式，无法仅凭 JSON 证明模型实际执行。

四、缺项与测试

validate 默认要求四类组件至少各有一次真实记录。只有 RGB/终态 CSV/物理 trace
不能还原接触信念、候选预测或精度误差。允许临时查看已有部分时：
  python task1_visualize.py render --input RUN --output NEW --allow-missing
缺项面板显示 N/A，不用零填补。不要将这种预览作为完整机制验证。

运行自测（不用模型、不用 GPU，输出明确标为 TEST FIXTURE）：
  python test_toolkit.py
  python make_test_fixture.py --output /path/to/test_fixture
  python task1_visualize.py render --input /path/to/test_fixture --output /path/to/test_videos --allow-test-data --fps 10

测试夹具只验证输入格式、因果时间对齐、投影、三路编码和错误处理，不是 Task 1
实验结果。每个测试视频帧都有 TEST FIXTURE / NOT EXPERIMENTAL DATA 标识。
正式验收：同学使用真实 Task 1 主模型跑一个新回合，记录本协议数据，通过 validate，
然后核对 RGB 对齐、接触边、选择索引、实际 H/K/precision 和末尾时间戳。

每次渲染生成 render_receipt.json：记录输入文件 hash、checkpoint、代码 hash、
显示比例/播放速度、输出视频 hash、逐帧解码数量和缺项。原输入保持不变。
输出还有每种视频的首/中/末预览 PNG，便于检查；没有复制未来帧填充历史。
