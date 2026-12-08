# Motion timing probes for the deploy shell

The recorded launcher consumes the ordinary stamped pose and twist topics. It assigns a separate local generation to each callback. The two optional source patches add the identity of the TF correction incorporated into each estimate. They keep the estimator's numerical time inputs and the existing topics. Use an isolated bridge checkout and estimator overlay on the Linux deployment host.

For the estimator, start in the project root in the deploy shell. The patch targets the wheel for `drone-estimators==0.1.0` pinned by this project.

```bash
export TIMING_PATCH_DIR="$PWD/tools/hardware_timing"
export TIMING_OVERLAY="$PWD/ros_ws/timing_overlay"
mkdir -p "$TIMING_OVERLAY"
python -c 'import importlib.metadata as m, os, shutil; assert m.version("drone-estimators") == "0.1.0"; shutil.copytree(m.distribution("drone-estimators").locate_file("drone_estimators"), os.path.join(os.environ["TIMING_OVERLAY"], "drone_estimators"))'
patch --dry-run -d "$TIMING_OVERLAY" -p1 < "$TIMING_PATCH_DIR/drone-estimators-0.1.0.patch"
patch -d "$TIMING_OVERLAY" -p1 < "$TIMING_PATCH_DIR/drone-estimators-0.1.0.patch"
PYTHONPATH="$TIMING_OVERLAY:${PYTHONPATH:-}" python -m drone_estimators.ros.node
```

For the bridge, apply the patch in a checkout of `learnsyslab/motion_capture_tracking` at revision `01d38c028387f6559ab4f8f1c75827d4ba128bde` with its corresponding submodules. Build the instrumented package in its workspace, source its setup, and launch the usual bridge with TF broadcasting enabled.

```bash
git -C ros_ws/src/motion_capture_tracking apply --check "$TIMING_PATCH_DIR/bridge-01d38c0.patch"
git -C ros_ws/src/motion_capture_tracking apply "$TIMING_PATCH_DIR/bridge-01d38c0.patch"
(cd ros_ws && colcon build --packages-select motion_capture_tracking --cmake-args -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
source ros_ws/install/setup.bash
ros2 launch motion_capture_tracking launch.py
```

The patch also exposes a fixed synthetic rigid body named `timing_probe` in libmotioncapture's mock backend. To check a built bridge and estimator together, use a separate ROS domain in both deploy terminals and launch these commands.

```bash
ROS_DOMAIN_ID=214 ros2 run motion_capture_tracking motion_capture_tracking_node --ros-args -p type:=mock -p timing_test_body:=true -p broadcast_tf:=true
ROS_DOMAIN_ID=214 PYTHONPATH="$TIMING_OVERLAY:${PYTHONPATH:-}" python -m drone_estimators.ros.node --drone_name timing_probe
```

Inspect `/hardware_timing/bridge_frame` and `/drones/<name>/estimate/provenance` on a disarmed run. Match each pose and twist by its actual header stamp and field. The bridge sequence counts acquired frames, including frames skipped by the publish-rate limiter. Its steady-clock timestamp is sampled after the backend delivers a frame. The connector uses this timestamp for age only when the bridge and consumer share the Linux boot ID. Keep a single source per recorded estimate and mocap TF stream. Repeated stamps or missing metadata leave the join unresolved. Camera capture time remains empty. Correction call boundaries measure the host's call, which can include asynchronous JAX work.

The onboard collector requests fresh, one-shot log blocks before and after the run. The first device timestamp in each new stream falls between the host's start request and its first sample read. Both interval endpoints are retained. The firmware TOC, RPYT mode, controller and estimator settings when readable, raw sampled values and units are in the manifest and trace. Each battery block requests a 100 ms period and records the installed source (`pm.vbat` in V or `pm.vbatMV` in mV) plus normalized volts. Inspect actual sample intervals, missing channels, motor order and firmware signal semantics on the rig.
