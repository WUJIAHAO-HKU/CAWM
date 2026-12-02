# Adhesive Cube Scene

## Purpose

This is a scene-level demonstration of a small metal cube adhering to the gripper after the fingers open. It is intended to make the cohesive effect easy to see in recorded RGB video. It is a scripted physics comparison, not a learned-policy result or evidence that QAWM-Contact outperforms another model.

## Scene

- Robot and gripper: the existing Mini Franka arm (`Mini/assets/runtime/franka_mini.usd`) with its original narrow, needle-like gripper tips. The scene reuses the asset; the arm is not redrawn.
- Table: the existing Mini table (`Mini/assets/runtime/table/table.usd`).
- Movable object: a 50 µm metal-looking cube (25 µm half-side), with a polished steel appearance.
- Fixed support: a 350 µm metal-looking cube, with a visually distinct brushed-steel finish.
- Scale and views: object/support dimensions are in the micro-scale range; review recording uses a 512x512 wrist view and a fixed oblique view.
- Simulation: 1 kHz physics and 10 Hz control in the showcase runs. Object and contact truth is recorded for isolated diagnostics only; it is not model input or training supervision.

The metal finishes are visual materials. The declared object density and contact parameters are simulation assumptions, not measured properties of fabricated cubes.

## Adhesion Model

Dry PhysX contact and friction are retained. An independent, synthetic finite-range cohesive attraction is added between the small cube and each gripper tip; a weaker attraction can also act between the small cube and the support. The attraction is applied as an equal-and-opposite force pair and falls quadratically to zero at the configured range. It acts only in the declared near-contact region, so this scene does not model long-range attraction before the surfaces approach.

The regular diagnostic defaults are 0.5 µm range, 4 nN peak force per finger, and 2 nN at the support. The more visible showcase overrides these with a 30 µm range and 30 nN per finger; support attraction remains 2 nN. Those showcase values are deliberately display-strength synthetic parameters. They have not been calibrated against a particular metal, surface roughness, humidity, or measured pull-off force. The implementation does not separately resolve van der Waals, capillary, or electrostatic forces.

## Recorded Demonstration

The `adhesion-showcase` mode uses one frozen action schedule for both conditions:

1. Approach and close around the cube.
2. Lift it about 300 µm.
3. Open the fingers to 75 µm while in the air.
4. Retreat a further 150 µm and hold.

The schedule hash is `4d62d9f31d4cbbc034f93c819ecfb9d8edf9c141021724c43fed7845f0c56cf7` for both runs. Exact placement on the support is not the objective; the visible question is whether the cube releases or remains attached to the opened gripper.

| Condition | Run | Observed result |
|---|---|---|
| Dry | `native-arm-adhesion-showcase-dry-20261029-r2` | The cube returns to the support after the gripper opens; final support gap is approximately 0 µm. |
| Enhanced synthetic adhesion | `native-arm-adhesion-showcase-enhanced-20261029-r2` | The cube follows the opened gripper and ends about 470 µm above the support. |

Each run has 184-frame overview and wrist videos. They are stored in the shared video folder:

`/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/videos/`

Files to review:

- `native-arm-adhesion-showcase-dry-20261029-r2-overview--01--adhesion-showcase-review.mp4`
- `native-arm-adhesion-showcase-dry-20261029-r2-wrist--01--adhesion-showcase-review.mp4`
- `native-arm-adhesion-showcase-enhanced-20261029-r2-overview--01--adhesion-showcase-review.mp4`
- `native-arm-adhesion-showcase-enhanced-20261029-r2-wrist--01--adhesion-showcase-review.mp4`

The folder's `index.html` provides the video gallery. The recorded dry and enhanced clips are an apples-to-apples scripted ablation with the same commanded motion; they are not a comparison between QAWM and common learned models.

## Current Limitations

- The enhanced showcase demonstrates an obvious, intentional cohesive effect, but its force and range are not physical material calibration. Do not interpret it as quantitative evidence for a specific real metal interface.
- Needle-tip penetration remains unresolved. The enhanced showcase recorded minimum left/right tip separations of approximately -0.42 µm and -0.03 µm; this does not pass the 0.1 µm penetration tolerance.
- This scene and its diagnostic trajectories have not been used to train a policy. Selector and model training remain disabled.
- The clips establish only the behavior of this simulator setup and fixed action schedule. They do not establish task success rates or superiority over other models.

## Source

Scene and review implementation: `Mini/contact_physics_v1/arm_environment.py`, `arm_config.py`, `arm_review.py`, and `adhesion.py`.
