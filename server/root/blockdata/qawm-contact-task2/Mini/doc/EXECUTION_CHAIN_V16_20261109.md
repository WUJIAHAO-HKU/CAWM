# QAWM execution chain v16

The active execution repair is /root/qawm-execution-repair-v16-20261109 on EBCloud.
Actual trained QAT178 replaces the v7 real format-test weights. Policy module loading is source-bound and excludes the stage-rule horizon override.
FP16/H1/K8 and native W8A8/H1/K8 each executed a native action; each logged 1,028 precision-layer calls. These are development integration calls, not task success rates.
Task1 new circular-envelope native fixture passed all eight endpoint checks at 24 kHz with equivalent physical unit scaling; independent fresh-process replay passed with 240,000 rows and all 20 state/force columns bitwise identical. This is not the original historical Task1 mesh or learned Task1 policy replay.
The matched trial -> learned utility fitting -> QAT178 native closed loop pipeline is running. All raw trial records, optimizer snapshots, replay records, and strict audits are kept there. CHAIN_AUDIT.json is authoritative. Authored paper aggregates are not retrospectively attributed to these executions.
Run audit_chain.py strictly; --allow-incomplete reports progress only. Full Task2 success is not yet established.


### v16 allocator and native-loop update 2026-11-09 01:53
Completed 12/12 matched native configuration trials. Utility regressor completed 600 optimizer updates; resumed unchanged state at step 80 using one CPU thread to remove 320-thread oversubscription. Independent step-599 to step-600 model, optimizer and deployed-weight equality checks passed. Frozen QAT178 plus learned allocator is running Task2 with the full graph/physics/residual architecture. Native closed-loop success and independent action replay remain pending. See /root/qawm-execution-repair-v16-20261109/CHAIN_AUDIT.json and task2-learned-r1/status.json. These new real-environment execution records do not retrospectively generate authored paper aggregates.
