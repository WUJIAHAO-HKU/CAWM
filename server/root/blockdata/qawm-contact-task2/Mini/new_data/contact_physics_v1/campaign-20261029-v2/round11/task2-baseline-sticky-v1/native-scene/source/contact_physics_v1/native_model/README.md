# Native QAWM-Contact: 29 October 2026 campaign

The current task is the 50 um metal cube / 350 um fixed-support scenario with dual RGB512 and declared robot telemetry/calibration. It is distinct from old sphere proxies and RGB96 Task-1 insertion.

## Measured state

The default 1x1-keypoint-head package has 885,095 resident parameters; the optional 5x5 head has 888,167. Hybrid execution does not use all resident heads. Following the historical two 200-update warmups, three matched perception variants each completed seeds0/9 for 1000 updates on six training and two prediction-holdout episodes. Only visual convolutions and keypoint heads were updated: 57,986 parameters in the base and 61,058 in the 5x5 candidate. Supervision is the RGB-visible gold-region centroid and target marker, not physical COM or simulator pose. World-model and QAT-student updates remain zero; scene, orientation and control qualification flags remain false.

The original 833,173-parameter untrained checkpoint/manifest are historical artifacts and must not be overwritten. Source-v3 passed 108 CPU tests without skips and H10 valid-geometry forward/backward on both A100 cards. Those are numerical tests, not task SR.

## Contracts and dynamics

The adapter consumes actual same-frame optical extrinsics (right/down/forward), public RGB, robot telemetry, executed-action memory and declared fixed geometry. Simulator object pose, contact truth, adhesion parameters, success flags and future images never enter the policy. Real-image posterior and image-free imagined rollout are separate. Missing initial geometry is rejected by imagine rather than treated as a zero-position physical body. World training reports geometry coverage; invalid windows only permit visible-RGB warmup and do not increase world-update counts.

hybrid, residual_off, physics_only and learned_transition are distinct. Residual-off still retains learned contact belief; physics-only does not use learned dynamic gates. The learned transition shares actuator prediction but does not call the contact solver.

The contact surrogate has quaternion/angular velocity, unilateral normal response, friction limited by existing normal load, finite-range attraction and local residual impulses followed by constraints. Impulse and angular computations are nondimensionalized to avoid SI inertia adjoint overflow. Support attraction/impulse acts at the contact patch centroid, not an arbitrary corner. Needle geometry remains a compact proxy; closure stiffness and command-tip offset are declared uncalibrated priors. Regression tests do not establish PhysX or material equivalence.

## Training and artifacts

Run: python -m Mini.contact_physics_v1.native_model.training --help

Datasets require the public-input manifest, isolated reset groups, executed-action alignment and RGB-visible annotation masks. Diagnostic scripted trajectories and privileged pose targets are rejected. Use --stage perception for appearance warmup. World fitting requires qualified scene physics and valid initial public geometry; optimizer updates never promote qualification. Total, perception and world counters are separate; legacy totals are not evidence of world training. MPPI requires world updates plus scene/camera/orientation gates, uses warm start and rescores its returned sequence.

## Published appearance option and physical reference

Use --keypoint-kernel-size 5 explicitly for a new 5x5 perception run; default1 remains compatible with historical head1 configurations. Published artifacts are qawm_contact_appearance_kernel5_seed0_1000_20261029.pt and seed9_1000_20261029.pt, with appearance_kernel5_release_20261029.json. Both saved configurations reload as kernel5, with perception1000/world0 and unchanged qualification flags. The original initialization and earlier200-update artifacts remain immutable.

The matched native-scene probe at2000Hz found that restoring the official TGS velocity-iteration default1 preserves a20um lift and release while reducing held x oscillation from0.14901um to0.001431um. Effective requested position counts remain cube32 and articulation/scene maximum192. The canonical velocity default is corrected to1; generic physics_hz remains1000, while the separately named reference profile fixes the tested2000Hz configuration. This is one engineering reference condition, not broader material or task qualification. Effective config/USD/tensor availability and a stable settings fingerprint are recorded separately from policy inputs.

## QAT

Selective QAT covers supported Linear and GRU GEMMs while camera geometry, physical quantities, recurrent nonlinearities and constraints remain floating point. Standard W8A8 [-128,127] numerics are explicit metadata. Freeze observers, convert to FrozenQDQ, then export ONNX. Frozen weight codes come from the original frozen FakeQuant result to avoid boundary rounding differences. Legacy QAT checkpoints without declared ranges are not silently reinterpreted. FrozenQDQ is a floating arithmetic/export reference, not an INT8 GPU engine. QAT requires a trained floating world-model teacher; appearance warmup cannot substitute for it.

The optional onnx_export.py helper normalizes only strictly verified FrozenQDQ weight subgraphs to int8-initializer-to-DQ form. It preserves integer codes/scales/axes/zero points and rejects unknown/shared/nonstandard cases. Six CPU regressions and18 reference cases preserve outputs exactly. A329-parameter operator fixture, not the full Contact model, built and executed using the same TensorRT10.13.3.9 Python builder/runtime:4/4 GEMMs used realINT8, floating GRU gates/state arithmetic remained floating, and max output difference from PyTorch was5.96e-8. Older CLI8.5 failures are retained; modern success is not8.5 compatibility. No full-model speedup benchmark or QAT task result is claimed.

## Records

See Mini/doc/CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and the immutable source/data SHA manifests. Preserve failed runs, raw labels and original checkpoints. User confirmed no Task-2 successful human-visual/learned-policy demonstrations are available; formal ACT/DP/pi0.5 behavioral cloning remains pending.
