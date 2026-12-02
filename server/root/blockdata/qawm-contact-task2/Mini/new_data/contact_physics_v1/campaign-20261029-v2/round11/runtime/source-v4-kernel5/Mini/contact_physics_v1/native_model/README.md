# Native QAWM-Contact: 29 October 2026 campaign

The current task is the 50 um metal cube / 350 um fixed-support scenario with dual RGB512 and declared robot telemetry/calibration. It is distinct from old sphere proxies and RGB96 Task-1 insertion.

## Measured state

The resident package has 885,095 parameters, including separate orientation and pure-learned-transition heads. Hybrid execution does not execute all resident heads. Two appearance warmups completed on A100 GPU0/1, seeds0/9, 200 actual optimizer updates each. Supervision is the RGB-visible gold-region centroid and target marker, not physical center-of-mass or simulator pose. There are zero new world-model training updates. Physics, orientation and control qualification remain false.

The original 833,173-parameter untrained checkpoint/manifest are historical artifacts and must not be overwritten. Source-v3 passed 108 CPU tests without skips and H10 valid-geometry forward/backward on both A100 cards. Those are numerical tests, not task SR.

## Contracts and dynamics

The adapter consumes actual same-frame optical extrinsics (right/down/forward), public RGB, robot telemetry, executed-action memory and declared fixed geometry. Simulator object pose, contact truth, adhesion parameters, success flags and future images never enter the policy. Real-image posterior and image-free imagined rollout are separate. Missing initial geometry is rejected by imagine rather than treated as a zero-position physical body. World training reports geometry coverage; invalid windows only permit visible-RGB warmup and do not increase world-update counts.

hybrid, residual_off, physics_only and learned_transition are distinct. Residual-off still retains learned contact belief; physics-only does not use learned dynamic gates. The learned transition shares actuator prediction but does not call the contact solver.

The contact surrogate has quaternion/angular velocity, unilateral normal response, friction limited by existing normal load, finite-range attraction and local residual impulses followed by constraints. Impulse and angular computations are nondimensionalized to avoid SI inertia adjoint overflow. Support attraction/impulse acts at the contact patch centroid, not an arbitrary corner. Needle geometry remains a compact proxy; closure stiffness and command-tip offset are declared uncalibrated priors. Regression tests do not establish PhysX or material equivalence.

## Training and artifacts

Run: python -m Mini.contact_physics_v1.native_model.training --help

Datasets require the public-input manifest, isolated reset groups, executed-action alignment and RGB-visible annotation masks. Diagnostic scripted trajectories and privileged pose targets are rejected. Use --stage perception for appearance warmup. World fitting requires qualified scene physics and valid initial public geometry; optimizer updates never promote qualification. Total, perception and world counters are separate; legacy totals are not evidence of world training. MPPI requires world updates plus scene/camera/orientation gates, uses warm start and rescores its returned sequence.

## QAT

Selective QAT covers supported Linear and GRU GEMMs while camera geometry, physical quantities, recurrent nonlinearities and constraints remain floating point. Standard W8A8 [-128,127] numerics are explicit metadata. Freeze observers, convert to FrozenQDQ, then export ONNX. Frozen weight codes come from the original frozen FakeQuant result to avoid boundary rounding differences. Legacy QAT checkpoints without declared ranges are not silently reinterpreted. FrozenQDQ is a floating arithmetic/export reference, not an INT8 GPU engine. QAT requires a trained floating world-model teacher; appearance warmup cannot substitute for it.

## Records

See Mini/doc/CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and the immutable source/data SHA manifests. Preserve failed runs, raw labels and original checkpoints. User confirmed no Task-2 successful human-visual/learned-policy demonstrations are available; formal ACT/DP/pi0.5 behavioral cloning remains pending.
