# OnTouch

A robotics research codebase for tactile-driven manipulation. It covers the full pipeline: camera and tactile sensor streaming, multi-modal data collection, 3D object perception, depth-to-touch synthesis, force estimation via Sparsh, and closed-loop evaluation on static grasping tasks.

---

## Modules

### Hardware & Sensing

| Module | Description |
|--------|-------------|
| [camera](camera/README.md) | Python wrappers for Intel RealSense and Orbbec RGB-D cameras with a unified streaming interface. |
| [digit_session](digit_session/README.md) | Robust DIGIT tactile sensor wrapper with USB auto-reconnect and stale-frame detection. |
| [gripper](gripper/README.md) | Scripts for Franka Hand gripper control over FCI and via the RPC server. |
| [robot](robot/README.md) | Scripts for FR3 robot arm control: homing, moves, pose reading, trajectory rollout. |
| [servers](servers/README.md) | XML-RPC servers that expose hardware (FR3 arm + gripper) over the network. |
| [clients](clients/README.md) | General-purpose XML-RPC client for communicating with hardware servers. |
| [calibration](calibration/README.md) | Hand-eye calibration tools for robot-camera extrinsic estimation (AprilGrid / Kalibr). |

### Perception

| Module | Description |
|--------|-------------|
| [sam](sam/README.md) | SAM2 and SAM3 segmentation wrappers for streaming and offline inference; SAM3D mesh extraction. |
| [threeDPerception](threeDPerception/README.md) | Online ICP-based object pose tracking and offline batch reconstruction. |
| [RoMa_session](RoMa_session/README.md) | RoMa dense feature matching session with interactive and programmatic query support. |
| [cotracker_session](cotracker_session/README.md) | CoTracker3 online point tracking session with click UI and trajectory overlays. |

### Data & Learning

| Module | Description |
|--------|-------------|
| [collection](collection/README.md) | Interactive multi-modal data collector: synchronized RGB-D, tactile, kinematics, and segmentation. |
| [datasets](datasets/README.md) | PyTorch dataset pairing rendered depth patches with background-subtracted Digit tactile images. |
| [depth_patch_renderer_session](depth_patch_renderer_session/README.md) | Real-to-sim renderer: replays recordings in MuJoCo to generate synthetic Digit depth patch images. |
| [D2T](D2T/README.md) | Depth-to-Touch UNet: predicts background-subtracted tactile images from depth contact patches. |
| [sparsh](sparsh/README.md) | Sparsh force and contact estimation from live Digit sensor streams. |

### Evaluation & Utilities

| Module | Description |
|--------|-------------|
| [evaluation](evaluation/README.md) | End-to-end static grasping evaluation pipelines using D2T or Tacto-MuJoCo tactile rendering. |
| [visualization](visualization/README.md) | Scripts for visualizing datasets, depth-to-touch pairs, and force controller outputs. |
| [utils](utils/README.md) | Shared utilities: SE(3) transforms, camera intrinsics, robot constants, MuJoCo helpers. |
| [playground](playground/README.md) | Exploratory scripts for 3D reconstruction, point cloud experiments, and image utilities. |

---

## References

- **RoMa**: Edstedt, J. et al. (2023). *RoMa: Robust Dense Feature Matching*. arXiv:2305.15404. [Project Page](https://parskatt.github.io/RoMa/)
- **SAM 2**: Ravi, N. et al. (2024). *SAM 2: Segment Anything in Images and Videos*. arXiv:2408.00714. [GitHub](https://github.com/facebookresearch/sam2)
- **CoTracker**: Karaev, N. et al. (2023). *CoTracker: It is Better to Track Together*. arXiv:2307.07635. [Project Page](https://co-tracker.github.io/)
- **Sparsh**: Higuera, C. et al. (2024). *Sparsh: Self-supervised touch representations for vision-based tactile sensing*. arXiv:2410.24090. [Project Page](https://sparsh-ssl.github.io/)
- **DIGIT**: Lambeta, M. et al. (2020). *DIGIT: A Novel Design for a Low-Cost Compact High-Resolution Tactile Sensor*. IEEE RA-L 5(3). [GitHub](https://github.com/facebookresearch/digit-interface)
- **Tacto**: Wang, S. et al. (2020). *Tacto: A Fast, Flexible, and Open-source Simulator for High-Resolution Vision-based Tactile Sensors*. arXiv:2012.08495. [GitHub](https://github.com/facebookresearch/tacto)
