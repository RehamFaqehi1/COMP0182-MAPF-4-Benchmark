# COMP0182 | Real-World Multi-Agent Systems

Two ROS 2 tasks for TurtleBot3 Burger robots in a surveyed indoor arena. **Task 1** uses one robot to read three fruit signs and park in the matching room. **Task 2** uses two robots to exchange positions and compares four multi-agent path finding (MAPF) planners.

## Simulation results

[Selected Gazebo runs](Results/Simulation/README.md) · [Task 1 recordings](task1/results/) · [Task 2 recordings](task2/results/benchmark/swap1/) · [Comparison CSV](task2/results/benchmark/swap1/comparison.csv) · [Interactive comparison](task2/results/benchmark/swap1/comparison.html)

Open the HTML files locally after downloading or cloning the repository.

[All seven selected runs](Results/Simulation/README.md) · [Task 1 results](Results/Simulation/Task1/Task1_Results.pdf) · [Task 2 comparison](Results/Simulation/Task2/Task2_MAPF_swap1.pdf) · [Task 2 metrics](Results/Simulation/Task2/swap1_summary.csv)

The three fruit searches and four position swaps below each passed their Gazebo checks. These selected runs describe one trial per target or planner. They do not measure reliability across all attempts.

| Task 1 target | Room | Time in Gazebo | Path length |
|---|---:|---:|---:|
| Apple | 3 | 133.6 s | 3.300 m |
| Banana | 2 | 150.7 s | 3.724 m |
| Strawberry | 1 | 168.6 s | 4.594 m |

| Task 2 planner | Planning time on the host | Execution time in Gazebo | Mean swap error |
|---|---:|---:|---:|
| Reservation-based | **5.17 s** | **94.9 s** | 2.53 cm |
| Joint A* | 8.97 s | 99.2 s | **2.15 cm** |
| CBS | 6.17 s | 124.2 s | 2.29 cm |
| Parking-and-Wait | 5.98 s | 201.2 s | 2.63 cm |

The Task 2 simulations used the same configured starts, Fast DDS and the [v3 launcher](run_joint_rviz_v3.py). The console summaries preserve the recorded outcomes. The separate [physical archive](Results.md) and [offline examples](Examples/Task2/) document other experiments.

| I want to… | Start here |
|---|---|
| Build the project for the first time | [First run](#first-run) |
| Search for a fruit in simulation | [Task 1 in Gazebo](#task-1-in-gazebo) |
| Compare plans without ROS or robots | [Offline planning](#offline-planning) |
| Record four simulated swaps, one at a time | [Task 2 in Gazebo](#task-2-in-gazebo) |
| View the paths while the robots move | [RViz](#rviz) |
| Run on the real arena | [Field setup](#field-setup) · [Task 1](#task-1-on-one-robot) · [Task 2](#task-2-on-two-robots) |
| Interpret results and find traces | [Benchmark rules](#benchmark-rules) · [Results and replays](#results-and-replays) |
| Understand or debug the implementation | [System design](#system-design) · [Tests](#tests) · [Troubleshooting](#troubleshooting) · [Source guide](#source-guide) |

**Before using hardware**, read [Field setup](#field-setup). The bundled examples demonstrate offline planning. The [archived physical runs](Results.md) come from earlier versions. The four-way comparison covers simulation only.

## First run

### Environment

Use a fresh Ubuntu 22.04 Bash terminal with Python 3.10 and ROS 2 Humble. On Windows, use the Ubuntu terminal in WSL 2 with WSLg. Keep the project and its build folders in the Linux home directory. The commands below assume a checkout in `~/group37_ws/COMP0182-MAPF-4-Benchmark`.

| Mode | Required on the computer |
|---|---|
| Offline plans | Make, Python 3.10+, NumPy, PyYAML, SciPy and OpenCV. Matplotlib and Pillow support analysis and plots. |
| Gazebo | ROS 2 Humble, colcon, CMake, Nav2, RViz2, Gazebo Classic, `gazebo_ros`, TurtleBot3 Burger models and a working display. The runner uses `unshare`, `mount` and `ip` for isolation. |
| Camera and perception | OpenCV with ArUco, `cv_bridge`, `ffmpeg_image_transport`, its message and encoder/decoder packages, Qt 5 and GStreamer development libraries. The video source is bundled in [third_party](third_party/). |
| Physical runs | The course ROS installation, assigned robot names, IP addresses, domain, approved map, localisation, navigation and the course Zenoh setup. |

The repository contains the project source. ROS, Gazebo and the course workstation tools are separate installations. Use the system Python environment for ROS dependencies. The simulation runner starts a clean environment, so packages installed only in a virtual environment may be unavailable. Optional video rendering uses Node.js, Playwright, Chromium and FFmpeg. Re-surveying an arena also requires RTAB-Map, map-saving and teleoperation tools.

### Clone the repository

Use an account that has access to the private repository. If you already have a checkout, use its project root.

```bash
mkdir -p ~/group37_ws
cd ~/group37_ws
git clone https://github.com/RehamFaqehi1/COMP0182-MAPF-4-Benchmark.git
cd COMP0182-MAPF-4-Benchmark
sha256sum --quiet -c SHA256SUMS.txt
```

The checksum list covers the committed snapshot. Rebuilding comparisons after additional experiments changes the generated reports.

### Build and run Task 1 first

On a configured course machine, this single block builds Task 1 and launches a strawberry search from the lower-left bay. The `&&` operators stop the sequence if a preceding command fails. RViz opens after localisation. **This command runs in simulation only.**

```bash
cd ~/group37_ws/COMP0182-MAPF-4-Benchmark &&
source /opt/ros/humble/setup.bash &&
make -C task1 build &&
python3 rehearse.py sim-search --side left --bay-hint --fruit strawberry --turns
```

This simulation uses Fast DDS. See [Task 1 in Gazebo](#task-1-in-gazebo) for the expected result and output files.

### Build both tasks

Run these commands from the project root to prepare the full project. If Task 1 is already built, `make -C task2 build` builds the remaining workspace.

```bash
cd ~/group37_ws/COMP0182-MAPF-4-Benchmark
source /opt/ros/humble/setup.bash
make check
make build
```

- `make check` validates the configuration, map files and a synthetic swap with four planners. It can run without ROS.
- `make build` uses separate `task1/ros2_ws` and `task2/ros2_ws` workspaces. Both tasks include packages named `planner` and `planner_interfaces`. Use these Make targets to avoid duplicate packages in a root-level colcon build.
- For hardware or Zenoh setup, `make doctor` checks **both** installations, the reference map and the selected middleware. It does not contact robots. The isolated Task 2 simulation also uses the Task 1 overlay.
- After a source change, rebuild the affected ROS workspace. Start a fresh shell when switching project versions.

The Zenoh configuration expects the following files.

```text
~/RMW_zenoh/scripts/workstation.py
~/RMW_zenoh/scripts/zenoh_router.sh
/opt/ros/humble/lib/rmw_zenoh_cpp/rmw_zenohd
```

For every new **simulation** terminal, change to the project root and source `/opt/ros/humble/setup.bash`. Run one simulation at a time. The runner starts the map, robot models, localisation and navigation inside an isolated network. Leave the hardware router closed.

## Task 1 in Gazebo

If you ran the first-run block, your first mission is already in progress. Otherwise, run the following after building.

```bash
# Run one target at a time
python3 rehearse.py sim-search --side left --bay-hint --fruit apple --turns
python3 rehearse.py sim-search --side left --bay-hint --fruit banana --turns
python3 rehearse.py sim-search --side left --bay-hint --fruit strawberry --turns
```

**Expected behaviour.** The robot starts in the lower-left bay, visits B1, B2 and B3, confirms all three signs, then parks in the room with the requested fruit. With `--order 312`, the expected signs are strawberry, banana and apple. The strawberry target is therefore **room 1**. Keep the RViz camera display open until the trial finishes.

| Option | Meaning |
|---|---|
| `--fruit strawberry` | Select `strawberry`, `banana` or `apple`. |
| `--side left` | Spawn in the lower-left bay. Use `right` for the lower-right bay. |
| `--bay-hint` | Tell the locator which bay was chosen. Omit to estimate the bay automatically. |
| `--order 312` | Permute the signs placed at B1, B2 and B3. The example keeps the observation sequence B1 → B2 → B3. |
| `--turns` | Count angular progress during turns as well as forward travel. |
| `--guided` | Pause for localisation and route review in a single simulation. |

The camera uses the `DICT_4X4_50` ArUco dictionary. IDs **7**, **23** and **42** mean banana, apple and strawberry respectively. The standard mission requires three fresh, consistent observations per sign.

### Record and export Task 1

Recording is automatic. The terminal prints a new directory under `~/.local/state/comp0182-practice/GAZEBO-search-*`. Open the printed replay when available. For the simulator verdict, inspect `verification.json` for `success`, the failure reason, `path_length_m`, `elapsed_sim_s` and final pose errors. A run that stops before movement may have only partial evidence.

To export mission statistics, replace `XXXX` with the exact suffix of that attempt. Use a fresh output directory for each export.

```bash
RUN="$HOME/.local/state/comp0182-practice/GAZEBO-search-XXXX"
OUT="task1/logs/sim_$(date -u +%Y%m%d_%H%M%S)"
python3 task1/scripts/compare_missions.py --no-plots --out "$OUT" "$RUN"/logs/missions/SIM_*.json
ls "$OUT"
```

The export includes `runs.csv`, `summary.csv` and, when stops were recorded, `stops.csv`. It reads the mission log. Gazebo's independent measurements and time base are in `verification.json`. Keep the two sources labelled separately.

## Task 2 planners

Robot A travels to B's recorded starting position and B travels to A's. The objective is an exchange of **XY positions**. Each robot's initial heading determines its exit approach. Final headings follow the approach to the destination bay.

| Method | Makefile `ALGORITHM` | Physical `field.py` selector | How the robots coordinate |
|---|---|---|---|
| Joint A* | `doors` | `doors` | Searches paired robot positions, evaluating moves and waits together. Each robot can advance when its movement dependencies are satisfied. |
| Reservation-based planning | `reservation` | `reservation` | Tries priority orders. The second search uses space-time A* around the first robot's reserved movements and waits. Both robots finish the phase before advancing. |
| Parking-and-Wait | `parking` | `parking` | One robot moves to a temporary holding point, the other crosses, then the parked robot finishes. Only one moves at a time. |
| Conflict-Based Search (CBS) | `cbs` | `doors-cbs` | Branches on swept movement conflicts and replans the constrained robot with time-expanded A*. Uses the same independent release policy as Joint A*. |

**CBS naming matters.** The benchmark saves the V3.1 corridor solver as `doors_cbs`. On hardware, use `doors-cbs`. The shorter `field.py` selector `cbs` runs the older grid exercise. The four-way benchmark excludes that exercise.

## Offline planning

Use this first to check the map and compare route geometry without moving a robot. From the project root, run each planner once with the same series name. This workflow does not require Gazebo.

```bash
make plan2 SERIES=plans1 ALGORITHM=doors
make plan2 SERIES=plans1 ALGORITHM=reservation
make plan2 SERIES=plans1 ALGORITHM=parking
make plan2 SERIES=plans1 ALGORITHM=cbs
make compare2 MODE=offline SERIES=plans1
```

Open `task2/results/benchmark/_offline/plans1/comparison.html`. Without `SERIES`, `make plan2` saves individual JSON plans under `task2/results/offline/`.

### Included example

| Planner | Combined planned distance | Controller phases |
|---|---:|---:|
| Joint A* | 5.025 m | 5 |
| Reservation-based | 5.306 m | 6 |
| Parking-and-Wait | 6.471 m | 8 |
| CBS with time-expanded A* | 5.154 m | 6 |

These values describe one saved-map case with identical starting poses and goals. A controller phase may include multiple search steps. Distances and phase counts alone cannot establish execution time, reliability or physical clearance.

[View the example paths](Examples/Task2/Task2_Four_Planners.html) · [Download the example CSV](Examples/Task2/Task2_Four_Planners.csv) · [Inspect each planner's JSON](Examples/Task2/)

For a different offline case, specify both robots as `x y yaw` in metres, metres and radians in the map frame. Use a new series and identical triples for all four methods. The example is rounded.

```bash
python3 task2/scripts/mapf_demo.py --series custom1 --algorithm doors \
  --a -0.44228 -0.95183 1.03980 --b -0.82503 1.08206 -2.10180
```

## Task 2 in Gazebo

The simulator resets A to the **lower-right** bay and B to the **upper-left** bay, facing their exits. The table shows the nominal starts rounded for readability. Each run obtains new localisation estimates and both live costmaps. These estimates can vary even when the spawn poses are identical.

| Robot | Bay | X (m) | Y (m) | Yaw (degrees) | Destination |
|---|---|---:|---:|---:|---|
| A | Lower right | −0.44228 | −0.95183 | +59.58 | B's starting position |
| B | Upper left | −0.82503 | +1.08206 | −120.42 | A's starting position |

The **v3 launcher** opens RViz within the isolated simulation, checks that both navigation stacks are active and records each attempt in `swap1`. It stages temporary copies of the launch files. Start one command at a time after building both workspaces.

```bash
source /opt/ros/humble/setup.bash
python3 run_joint_rviz_v3.py
python3 run_joint_rviz_v3.py --algorithm reservation
python3 run_joint_rviz_v3.py --algorithm parking
python3 run_joint_rviz_v3.py --algorithm doors_cbs
```

Generate the comparison after any attempt. The report shows which planners still need a matching pass.

```bash
make compare2 SERIES=swap1
```

Open `task2/results/benchmark/swap1/comparison.html` in a browser or `comparison.csv` in Excel. In WSL, open the directory with the following command.

```bash
(cd task2/results/benchmark/swap1 && explorer.exe .)
```

Each attempt has a unique timestamped directory. The comparison reads all saved attempts. A new trial can change the report without removing previous runs. Check the run IDs and eligibility when comparing results. The alternative `make record2` workflow in [Task2_Commands.md](Task2_Commands.md) uses a different launch profile.

## RViz

Set **Fixed Frame** to `map`. A path display shows what the planner asked the robot to follow. Use the recorded trajectory or replay to see where the robot actually travelled.

| Run | Open RViz | Path display or topic |
|---|---|---|
| Task 1 simulation | Opens automatically after localisation | **A* Plan** on `/plan` |
| Task 1 physical | `python3 field.py fruit1 rviz` | **A* Plan** on `/plan` |
| Task 2 simulation | Opens automatically with the v3 launcher | A on `/tb_exam/task1_path`, B on `/tb_peer/task1_path` |
| Task 2 physical | `python3 field.py duo1 rviz` | Both **swap path** displays on `/tb_111/task1_path` and `/tb_116/task1_path` for the example pair |

**Task 1.** Keep **CameraStream** and **Enable ArUco** enabled. The camera plugin publishes observations used by the mission. Check `/<robot>/camera/video_encoded`, `/<robot>/vision/observations` and `/<robot>/scan` if the view or detections are missing.

**Task 2.** The topic really is named `task1_path` for each robot. The controller publishes the reference paths when execution starts. To add a missing display, select **Add → Path**, choose the corresponding topic, set reliability to **Reliable** and durability to **Transient Local**. A is blue and B is orange. The physical `review` command displays the planned route before motion.

### Task 2 simulation option

The isolated simulation uses Fast DDS and its own ROS network. The launcher opens a single RViz window with a shared map and both reference paths at 6 fps. It disables the laser point overlay while the navigation stack continues to receive scans. In these trials the simulated laser and camera ran at 10 Hz per robot.

During the swap, the simulator processes queued callbacks before checking motion. It can allow up to 1.2 seconds of host receipt silence while Gazebo time advances and the sensor timestamps remain current. The sensor and transform age checks still use simulation time. No recorded v3 run in this set used the extension. These settings only apply in the isolated simulator.

## Field setup

Use the physical workflow only in the approved, supervised arena with a verified stop procedure. Stop Gazebo, manual navigation, teleoperation and any previous router. Check the map, sign wall, robot identities, chassis dimensions and sensor streams before any movement. If a check fails or the displayed route disagrees with the arena, cancel and verify that the robots are stationary.

The examples use `tb_111` for A, `tb_116` for B and ROS domain `111`. **Replace these and the IP placeholders with the assigned values.** This pair workflow requires both robots on the same ROS domain. The supervisor and operators must agree on the start poses. Use a fresh session name if `fruit1` or `duo1` already exists, and substitute it consistently.

Run the following in **each physical terminal**. T1 is the command terminal. Keep the other processes running in their own terminals until the relevant trial finishes.

```bash
cd ~/group37_ws/COMP0182-MAPF-4-Benchmark
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

| Terminal | Responsibility |
|---|---|
| T1 | Create the session, check sensors, request planning, review, confirm and collect results |
| T2 | One Zenoh router for the active task |
| T3 | AMCL localisation and map |
| T4 | RViz and the Task 1 camera |
| T5 | Task 2 navigation only. Task 1 starts its own navigation. |

Some terminal messages are in Chinese. `只显示命令，不启动 ROS` means the command is a preview and ROS has not started. At the motion prompt, `输入场次名` asks for the session name and `直接回车取消` means pressing Enter alone cancels. If a message is unclear, cancel and resolve it before authorising motion.

The examples use [the team map](task2/maps/team/arena_real.yaml), scale factor 3 and a speed cap of 0.07 m/s. Subdivision creates smaller planning cells while preserving the surveyed layout. The normal footprint model uses a square half-width of 0.09 m plus 0.02 m padding per side. The Task 2 doorway checks use 0.01 m padding on aligned segments and a 0.005 m planning reserve. These are software settings. Verify the actual wheel and chassis envelope before use.

## Task 1 on one robot

**T1 — register the survey and create the session.** Reuse `s2` only when the team arena and original sign wall match the reference. The current start is measured again. The robot reads the signs during the mission.

```bash
python3 prepare_survey.py
python3 field.py one fruit1 tb_111 111 --map task2/maps/team/arena_real.yaml --scale 3 --speed 0.07 --angled
python3 field.py fruit1 reuse s2
```

**T2 — start the router.** Replace `IP_A` with the assigned IPv4 address.

```bash
python3 field.py router IP_A
```

**T1 — check the robot.**

```bash
python3 field.py fruit1 check
```

**T3 — start localisation.** Wait for AMCL activation.

```bash
python3 field.py fruit1 localise compact
```

**T4 — open RViz.** Check the map, laser scans and camera stream.

```bash
python3 field.py fruit1 rviz
```

**T1 — preview the steps.** Use `--a2` for the lower-left bay or `--a1` for the lower-right bay, facing the signs. Omit the bay flag for automatic estimation with the original sign wall. The `--show` command prints the workflow without requesting motion.

```bash
python3 field.py fruit1 start strawberry --a2 --show
```

**T1 — start the supervised mission.** The launcher measures the start, prepares navigation and opens the route preview. Check the robot pose, heading, scan alignment and path. At the confirmation prompt, enter `fruit1` only when cleared to proceed. **Enter alone cancels.**

```bash
python3 field.py fruit1 start strawberry --a2
```

**T1 — after the robot stops**, replay the attempt and export today's UTC records. Use the trial date in `YYYYMMDD` form for a previous day. The undated `recap` prints a summary.

```bash
python3 field.py fruit1 replay
python3 field.py fruit1 recap "$(date -u +%Y%m%d)"
ls task1/logs/recaps/REAL_fruit1/
```

Review `field_review.csv` against the observed sign, room and final stop. Before switching tasks, confirm standstill and close T4, T3 and T2 with **Ctrl+C**.

## Task 2 on two robots

### Create the pair once

**T1 — assign A first and B second.**

```bash
python3 field.py pair duo1 tb_111 tb_116 111 --map task2/maps/team/arena_real.yaml --scale 3 --speed 0.07
```

**T2 — start one router for both assigned IP addresses.**

```bash
python3 field.py router IP_A IP_B
```

**T1 — check communication with both robots.**

```bash
python3 field.py duo1 check
```

**T3 — start localisation.** Wait for both AMCL instances to activate.

```bash
python3 field.py duo1 localise compact
```

**T4 — open the shared view.**

```bash
python3 field.py duo1 rviz
```

### Repeat for each physical trial

1. **Restore the marked starts.** A goes in the lower-right bay and B in the upper-left, each facing its exit. Keep both robots stationary. Use `--diagonal` only for this placement with the reference sign wall.
2. **T1 — localise and check both alignments.** Run these commands separately. Inspect the alignment images before saving either pose.

```bash
python3 field.py duo1 locate --diagonal
python3 field.py duo1 ready
python3 field.py duo1 align-a
python3 field.py duo1 align-b
```

3. **T1 — record fresh swap points.**

```bash
python3 field.py duo1 note S1
python3 field.py duo1 note S2
python3 field.py duo1 points
```

4. **T1 — copy one row only** into the same Bash shell. Use a new ID even when retrying a failed trial.

| Trial | Planner | Copy into T1 |
|---|---|---|
| r01 | Joint A* | `trial=r01 method=doors` |
| r02 | Reservation-based | `trial=r02 method=reservation` |
| r03 | Parking-and-Wait | `trial=r03 method=parking` |
| r04 | CBS | `trial=r04 method=doors-cbs` |

```bash
python3 field.py duo1 inspect "$method"
```

5. **T5 — start navigation.** The word `doors` selects the common controller settings for all four planners. Wait for both navigation stacks to activate.

```bash
python3 field.py duo1 nav doors
```

6. **T1 — plan with both live costmaps and review the result.** Check both paths, waits and clearances. A review is valid for five minutes and one use.

```bash
python3 field.py duo1 plan "$trial" "$method" --both-maps
python3 field.py duo1 review "$trial" "$method"
```

7. **T1 — request execution only after approval.** At the prompt, entering `duo1` confirms the approved trial. Enter alone cancels. If the start has changed, cancel and replan.

```bash
python3 field.py duo1 run "$trial" "$method"
```

8. **After both robots stop**, replay in T1 and close navigation in T5 with **Ctrl+C**. Leave T2–T4 running for the next trial.

```bash
python3 field.py duo1 replay "$trial"
```

Return to step 1 before selecting the next method. Starting directly from the previous endpoints would reverse the experiment. After the final trial, verify standstill and close the remaining processes.

**After an interruption**, verify that both robots have stopped and close navigation. Repeat localisation, point capture, planning and review with a fresh trial ID. For a different placement with the original sign wall, use `python3 field.py duo1 locate --auto-signs` in step 2 and keep those records in a separate comparison.

### Compare physical records

List the actual trial IDs in run order, including retries. The comparison reads existing records and does not request motion.

```bash
make compare2 SESSION=duo1 TRIALS="r01 r02 r03 r04"
(cd task2/results/benchmark/_physical/duo1 && explorer.exe .)
```

See [Task2_Commands.md](Task2_Commands.md) for the expanded commands with every trial ID written out.

## Benchmark rules

The comparison answers a specific question. **How did these four planner and movement policies perform on the same position swap?** Joint A* and CBS allow independent progress. The other two methods wait for both robots at phase boundaries. Execution time reflects those choices as well as route geometry.

| Check | Rule |
|---|---|
| Reference | First complete passing run in the series. For physical data, use the order supplied in `TRIALS`. |
| Starts and goals | For **each** robot, starting XY and target XY must each be within 0.02 m of the reference. Starting heading must be within 5°, accounting for angle wraparound. Offline comparisons require exact agreement. |
| Measurements | Gazebo uses simulator observations. Hardware uses the first recorded TF positions and initial headings from `door_tracking.csv`. Missing initial evidence or a position sampling gap over 0.5 s prevents eligibility. |
| Other controls | The comparison checks the map, robot identities, speed limits, controller settings and relevant simulator conditions. Use the same middleware, RViz settings and computer throughout a set. |
| Eligibility | A row needs `PASS` and either `REFERENCE` or `MATCH`. Failed, incomplete and mismatched rows remain visible. The four-way report is ready when each planner has at least one eligible pass. |

These tolerances apply to analysis only. For exact recorded agreement, run the following command. It refreshes the two reports for that series and preserves the raw attempts.

```bash
python3 task2/scripts/compare_benchmark.py --series swap1 --tolerance-m 0 --tolerance-deg 0
```

### Reading the metrics

| CSV field | Interpretation |
|---|---|
| `planning_s` | Wall time of the common planning call, including internal route checks. Initial localisation and costmap acquisition are outside this timer. |
| `duration_s` | Recorded execution duration in simulation time or physical elapsed time. |
| `phases` | Planned controller phases, including synchronisation boundaries. |
| `planned_m` and `travelled_m` | Sum of both planned path lengths and sum of both sampled trajectories, respectively. Per-robot values are also recorded. |
| `min_separation_m` | Smallest sampled centre-to-centre distance. Wall clearance and possible events between samples require separate assessment. |
| `max_goal_error_m` | Larger of the two final XY errors relative to the planned goals. |
| `a_shift_m`, `a_turn_deg`, `a_goal_shift_m` | Start displacement, start heading difference and target displacement for A. The same fields exist for B. |
| `cbs_expanded`, `cbs_conflicts`, `cbs_low_calls`, `cbs_low_expanded` | CBS search diagnostics. A conflict detected during planning is distinct from a collision during execution. |

Keep offline, simulation and hardware tables separate. Blank execution metrics in offline plans are expected. For repeated experiments, use the same number of attempts per method, rotate run order, retain failures and report the number of excluded trials with reasons. Summarise duration and distance over eligible passes, and report success counts with the total number attempted.

## Results and replays

All paths below are relative to the project root unless they begin with `~`. The runners create output directories as needed.

| Data | Location |
|---|---|
| Task 1 simulation | `~/.local/state/comp0182-practice/GAZEBO-search-*/` |
| Task 1 physical missions | `task1/logs/missions/REAL_*.json` |
| Task 1 field summaries | `task1/logs/recaps/REAL_fruit1/` |
| Task 2 offline series | `task2/results/benchmark/_offline/plans1/` |
| Task 2 native simulation logs | `~/.local/state/comp0182-practice/GAZEBO-swap-*/` |
| Task 2 recorded simulation series | `task2/results/benchmark/swap1/` |
| Task 2 field plans and profiles | `task2/results/field/duo1/` |
| Task 2 field trajectories and summaries | `task2/results/runs/REAL_duo1_<trial>/` |
| Task 2 physical comparison | `task2/results/benchmark/_physical/duo1/` |

A recorded Task 2 simulation begins with `attempt.json`, which holds the exact command, source directory and return code. Check `verification.json` for the independent outcome, `survey.json` for the plan, and `trial/summary.json` for execution measurements. Use `trial/events.csv` alongside `gazebo.csv` or `tf.csv` to investigate a stop. Early failures may have fewer files. Open `replay.html` when available.

**Historical evidence.** [Results.md](Results.md) describes three selected Task 1 successes and one V2 Joint A* position swap from 16 December 2026. [Open the archived replay](Results/Replay.html) locally after extraction. This selection cannot establish a success rate or validate the four-way benchmark. The historical results and the [new simulation summaries](Results/Simulation/) are listed separately.

## System design

The shared map supplies a common coordinate frame. Each robot uses odometry and laser scans for AMCL localisation. ROS 2 transforms connect the map, odometry and robot base frames. The Task 2 planner uses current costmaps from both robots before dispatch.

```mermaid
flowchart TD
    A["Arena map, odometry and laser scans"] --> B["AMCL and robot poses"]
    B --> C["Task 1 · Visit three observation points"]
    B --> D["Task 2 · Plan the position swap"]
    C --> E["ArUco confirmation and room selection"]
    E --> F["Nav2 · NavigateToPose"]
    D --> G["Validate paths and release conditions"]
    G --> H["Nav2 · FollowPath per robot"]
    F --> I["Motion feedback and recorded results"]
    H --> I
```

- **Task 1** uses a corridor planner that checks straight-line and turning clearance. With angled approaches enabled, it tries a corridor centreline and can use direction-aware A*. The navigation behaviour tree requests a path from the Student planner and follows it using Regulated Pure Pursuit.
- **Task 2** builds doorway approaches and corridor routes. The validator checks swept movements, including holds, before execution. The controller uses measured progress to release subsequent movements. A bounded search can stop without a route. The CBS variant prioritises fewer unresolved conflicts and does not guarantee the shortest execution time.
- **Evidence** comes from the mission logs and measured poses. The Gazebo observer independently checks the simulated result. The physical measurements rely on localisation estimates and operator review.

## Tests

Run the checks from the project root. No robot is needed for these offline tests.

```bash
make check
make mapf-test
make test
```

| Check | Result in the offline verification environment |
|---|---|
| `make check` | Configuration and synthetic swaps passed for all four methods. |
| `make mapf-test` | 28 targeted tests passed, including recording, eligibility, search, schedule validation and mocked dispatch. |
| `make test` | 520 tests ran across both workspaces. There were 21 failures, 29 errors and 29 skips. The failing and erroring test names matched the earlier project baseline in this environment. |

The verification environment lacked ROS 2. Many errors were missing ROS imports. Existing failures also include clearance and turn expectations from earlier configurations. The original V2.1 notes report a Gazebo swap stopping when transforms or odometry became stale. Recheck timing, localisation and the relevant tests on the target workstation before field use. The offline results do not establish live readiness.

## Troubleshooting

| Symptom | Check or action |
|---|---|
| `No rule to make target` | Run `pwd` and `ls`. The root should contain `Makefile`, `field.py`, `rehearse.py`, `task1/` and `task2/`. |
| Missing `colcon`, `rclpy` or ROS packages | Source Humble in a fresh Ubuntu shell. Check `command -v colcon`, `ros2 pkg prefix nav2_bringup` and the relevant package manifest. Rebuild the affected workspace. |
| `make doctor` reports a missing Task 2 workspace | If only Task 1 was built, complete `make -C task2 build` before checking both workspaces. |
| Zenoh router missing | Verify the three external paths under [First run](#first-run). For simulation, use the Fast DDS options above consistently. |
| WSL display or namespace error | Check `echo "$DISPLAY"` in a local graphical session. It should begin with `:` for this runner. Check that the computer permits Linux user, network and mount namespaces. |
| RViz has no path | Check the fixed frame, topic, durability and whether execution has started. For Task 2 simulation, see [the isolated RViz setup](#task-2-simulation-option). |
| Task 1 times out reading signs | Confirm live video, the CameraStream display, ArUco setting, marker dictionary, lighting and view of the board. |
| Stale TF, odometry or scan warnings | Stop the trial. Check the map server, AMCL, robot domain and active time source. `python3 field.py doctor --clock` checks local clock drift for about 45 seconds. It does not measure robot-to-host clock offset. |
| Review expired or the pose changed | Verify standstill, restore the intended setup, take fresh measurements, and plan and review with a new trial ID. |
| Comparison still pending | Check `outcome`, `check`, `eligible` and `note` in the CSV. Check the mode, series name, starting poses and controls. Preserve failed attempts. |

## Source guide

| Component | Files |
|---|---|
| Entry points | [Makefile](Makefile) · [Simulation](rehearse.py) · [Field workflow](field.py) · [Reference survey](prepare_survey.py) |
| Task 1 mission | [Autonomous search](task1/exercises/autonomous_search.py) · [ArUco reader](task1/exercises/aruco_reader.py) · [Corridor planner](task1/exercises/corridor_planner.py) |
| Task 1 configuration | [Navigation tuning](task1/config/nav_tuning.yaml) · [Marker layout](task1/config/static/sim_task.yaml) · [Navigation tree](task1/config/static/student_navigation.xml) |
| Task 2 map and geometry | [Arena YAML](task2/maps/team/arena_real.yaml) · [Arena image](task2/maps/team/real_arena.pgm) · [Reference survey](data/survey/) · [Doorway validation](task2/scripts/door_lanes.py) |
| MAPF implementations | [Joint A*](task2/scripts/relay_plan.py) · [Reservation and Parking](task2/scripts/mapf_extensions.py) · [CBS](task2/scripts/door_cbs.py) |
| Execution | [Schedule](task2/scripts/execute_schedule.py) · [Release checks](task2/scripts/relay.py) · [Controller](task2/scripts/relay_control.py) |
| Evaluation | [Task 1 analysis](task1/scripts/compare_missions.py) · [Task 2 recorder](task2/scripts/record_benchmark.py) · [Task 2 comparison](task2/scripts/compare_benchmark.py) |

The project builds on the [COMP0182 course starter](https://github.com/adelibasi/COMP0182-Labs-26-27). The bundled [encoded_ros_video](https://github.com/rusty-vibess/encoded_ros_video/tree/174ea20abcb231bd93fd57c01bf0ebfaa5d929e0) component has its own [licence](third_party/encoded_ros_video/LICENSE) and [revision record](third_party/video.repos).
