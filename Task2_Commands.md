# Task 2 | Planner commands

All four planners exchange the same two map positions. Use the root Makefile for offline plans and isolated simulations. For supervised physical runs use the field command in the last column.

| Planner | Makefile selection | Field selection |
|---|---|---|
| Joint A* | `ALGORITHM=doors` | `doors` |
| Reservation-based planning | `ALGORITHM=reservation` | `reservation` |
| Parking-and-Wait | `ALGORITHM=parking` | `parking` |
| Conflict-Based Search with time-expanded A* | `ALGORITHM=cbs` | `doors-cbs` |

The last row uses the supplied V3.1 corridor solver. Its recorded ID is `doors_cbs`. In `field.py`, the shorter name `cbs` still selects the older grid exercise, which is outside this benchmark.

## 1. Prepare the project

Extract the ZIP under your WSL home directory. In a fresh Ubuntu 22.04 Bash terminal, run the following from the new folder.

```bash
cd ~/COMP0182_MAPF_4_Benchmark
source /opt/ros/humble/setup.bash
make check
make mapf-test
```

For offline planning, Python 3.10 or later with the project dependencies, including NumPy, PyYAML, SciPy and OpenCV, is sufficient. On a computer without ROS, omit the `source` line. For simulation or field use, build the new workspace once with the course ROS 2 Humble installation.

```bash
make build
make doctor
```

Zenoh needs the course files `~/RMW_zenoh/scripts/workstation.py` and `zenoh_router.sh`, plus the Humble Zenoh router. Keep overlays from older versions out of these terminals.

### Continue a previously recorded Gazebo series

If the three previous `make record2` trials are already in this project's `task2/results/benchmark/swap1/`, proceed directly to Trial 4. If you extracted this version alongside the earlier benchmark, use this optional step from the **new root** before recording. Replace the path or series name if your old folder differs. The copy preserves the original data and skips existing files.

```bash
mkdir -p task2/results/benchmark/swap1
cp -an ~/COMP0182_V2.1_MAPF_Benchmark/task2/results/benchmark/swap1/. task2/results/benchmark/swap1/
make compare2 SERIES=swap1
```

Review the imported rows, then run Trial 4 with the same middleware settings. For a new series, skip the copy and start with Trial 1. Files from plain `make task2` runs have no series metadata. Collect those runs with `record2` for the comparison.

## 2. Record one planner at a time

For a Gazebo benchmark, use the following commands after the build. Each command launches **one** isolated simulation, including localisation and navigation. Wait for it to exit before running the next line. Keep the same series name across the four methods. You can close the terminal between trials and repeat the folder and ROS setup above.

**Trial 1 · Joint A\***

```bash
make record2 SERIES=swap1 ALGORITHM=doors
```

**Trial 2 · Reservation-based planning**

```bash
make record2 SERIES=swap1 ALGORITHM=reservation
```

**Trial 3 · Parking-and-Wait**

```bash
make record2 SERIES=swap1 ALGORITHM=parking
```

**Trial 4 · CBS with time-expanded A\***

```bash
make record2 SERIES=swap1 ALGORITHM=cbs
```

**Compare the recorded trials**

```bash
make compare2 SERIES=swap1
explorer.exe task2/results/benchmark/swap1
```

Open **comparison.html** to see results, starting poses and routes at the same scale. Use **comparison.csv** for Excel. On Linux, open the printed path directly. You can compare after any trial to check the starts and see which methods are still missing. This step only reads records and refreshes the two reports.

Each call to `record2` creates a timestamped folder in `task2/results/benchmark/swap1/`. It saves the command, the exact native run location, available measurements and the replay when the runner creates one. A retry appends a row. Keep failed attempts when reporting success rates. Use a new series name such as `swap2` for another set. Zenoh is the default. For local Fast DDS append `ZENOH=0` to **all four** record commands.

### How the starting points are checked

The example swaps the lower-right and upper-left bays. Every new simulation restores these initial poses. A new costmap and localisation estimate are obtained for each attempt. Both robots stay assigned to the same starting bays.

| Robot | Initial x (m) | Initial y (m) | Initial heading (°) | Target |
|---|---:|---:|---:|---|
| A | −0.44228 | −0.95183 | +59.58 | B's recorded start |
| B | −0.82503 | +1.08206 | −120.42 | A's recorded start |

These are nominal **simulation** coordinates. Physical trials use the supervised setup below. Offline planning uses identical inputs at full precision.

The first complete pass becomes the reference. The comparison checks each robot against that run. It flags shifts above **2 cm** in starting position or planned goal, or above **5°** in heading. These are analysis settings only. They do not change any motion or safety limits. For exact recorded agreement, run `python3 task2/scripts/compare_benchmark.py --series swap1 --tolerance-m 0 --tolerance-deg 0`. Exact agreement can be sensitive to localisation noise.

The comparison also checks the map hash, identities, controller speeds, arrival settings and relevant scenario settings. A failed, incomplete or mismatched run remains visible and is excluded from the performance comparison. Check the reason, correct the setup and repeat that method. The report confirms a four-way comparison once each method has an eligible pass. If the reference setup was wrong, start a new series.

| Metric | Meaning |
|---|---|
| Planning time | Wall time of the common route planning call, including its internal checks. Excludes initial localisation, costmap acquisition and movement. Older files without this timer show a blank. |
| Execution duration | From the start of joint execution through the end of the recorded trial, in simulated seconds or physical elapsed seconds. |
| Planned distance and travel | Sum of both robots' route lengths and sum of the sampled distances travelled. The CSV also gives each robot's results. |
| Minimum separation | Smallest sampled centre-to-centre distance. This metric alone cannot establish continuous collision avoidance. |
| Goal error | Larger of the two final XY errors relative to each planned target. |
| Phases | Number of planned controller phases. Joint A* and CBS permit independent progress. Reservation and Parking wait for both robots to finish each phase. |

Gazebo results use simulator observations. Physical results use estimated map-frame poses and the first measured headings. Offline results cover planning only. Report the three modes separately. For a more reliable comparison, repeat each method equally often, rotate the order and report failures alongside the spread of successful runs. A single set describes this swap and these configured movement policies.

### Compare only the saved-map plans

These commands work without ROS. Each call saves one validated plan. The final command requires exact agreement of the starting poses and goals. The outputs are under `task2/results/benchmark/_offline/plans1/`.

```bash
make plan2 SERIES=plans1 ALGORITHM=doors
make plan2 SERIES=plans1 ALGORITHM=reservation
make plan2 SERIES=plans1 ALGORITHM=parking
make plan2 SERIES=plans1 ALGORITHM=cbs
make compare2 MODE=offline SERIES=plans1
```

For a custom offline case, add the same `--series plans1`, `--a` and `--b` arguments to the Python example in the next section for each method. Pick a fresh name when changing poses.

## 3. Individual offline plans

Each command computes a position swap on the saved team map, using the same lower-right and upper-left example starts. It rechecks both routes and saves a separate JSON file under `task2/results/offline/`. This step sends no commands to robots.

```bash
make plan2 ALGORITHM=reservation
make plan2 ALGORITHM=parking
make plan2 ALGORITHM=doors
make plan2 ALGORITHM=cbs
```

To use a different pair of poses, pass both triples in map coordinates (x in metres, y in metres, yaw in radians). The example uses rounded test poses. The map and the robot headings must permit a doorway approach.

```bash
python3 task2/scripts/mapf_demo.py --algorithm reservation --map task2/maps/team/arena_real.yaml \
  --a -0.44228 -0.95183 1.03980 --b -0.82503 1.08206 -2.10180
```

The report includes `paths_m`, controller phases, distances, planned separation and validation. For CBS, `search.cbs` records the conflict tree and low-level search counts. For Reservation and Parking, `search.mapf` includes the priority order and waits. A parking plan also identifies the temporary holding point.

## 4. Single Gazebo run outside a series

Choose **one** command and let the trial finish before starting another. Use a local WSL graphical session with Gazebo Classic, Nav2, the course robot assets and support for Linux namespaces. The runner starts Gazebo in the background and handles localisation and navigation.

```bash
make task2 ALGORITHM=reservation
make task2 ALGORITHM=parking
make task2 ALGORITHM=doors
make task2 ALGORITHM=cbs
```

Zenoh is the default. For a local Fast DDS trial, append `ZENOH=0` to a simulation command. For example, `make task2 ALGORITHM=parking ZENOH=0`. The equivalent direct commands for the extensions are below. Run these only if you prefer the Python entry point.

```bash
python3 rehearse.py sim-swap --zenoh --diagonal --both-maps --algorithm reservation
python3 rehearse.py sim-swap --zenoh --diagonal --both-maps --algorithm parking
python3 rehearse.py sim-swap --zenoh --diagonal --both-maps --algorithm cbs
```

Each trial gets a new `~/.local/state/comp0182-practice/GAZEBO-swap-*` folder. Read `verification.json` for the outcome. A successful planning stage writes `survey.json`, and a recorded execution supplies the files under `trial/`. The runner generates `replay.html` if it has sufficient trajectory data. The extension commands do not accept the original planner's `--baseline`, `--compare` or `--detour` options.

## 5. Supervised physical workflow

**Experimental.** This package has not been validated on hardware. Complete the simulation and review the results before considering a physical trial. Use the lab's approved procedure, supervision, clear arena and verified stop method. Confirm the actual wheel and chassis envelope against the configured model. Keep manual teleoperation and simulation shut down during the field run. Stop if a check fails or a pose, heading or route disagrees with the arena.

### Start a fresh session

Run the following setup in **each** terminal. Replace `tb_111`, `tb_116`, the shared domain `111` and the IP placeholders below with your actual assignments. Both robots must already use the same assigned domain. The example assumes the original team map and sign wall. Robot A starts in the lower-right bay and B in the upper-left bay, each facing its exit.

```bash
cd ~/COMP0182_MAPF_4_Benchmark
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

**Terminal 1** creates a local session. Use a new name if `duo1` exists and substitute it everywhere below.

```bash
python3 field.py pair duo1 tb_111 tb_116 111 --map task2/maps/team/arena_real.yaml --scale 3 --speed 0.07
```

**Terminal 2** runs one router for both robots. Replace both placeholders with IPv4 addresses and leave the router running.

```bash
python3 field.py router ROBOT_A_IP ROBOT_B_IP
```

**Terminal 1** checks that both robots are visible.

```bash
python3 field.py duo1 check
```

**Terminal 3** starts localisation. Leave it running and wait for both AMCL instances to activate.

```bash
python3 field.py duo1 localise compact
```

**Terminal 4** opens RViz. Leave it open to check the map and laser scans.

```bash
python3 field.py duo1 rviz
```

**Terminal 1** estimates and records the current poses. Run each line separately. Use `--diagonal` only for the placement described above. Review both alignment images before saving S1 and S2.

```bash
python3 field.py duo1 locate --diagonal
python3 field.py duo1 ready
python3 field.py duo1 align-a
python3 field.py duo1 align-b
python3 field.py duo1 note S1
python3 field.py duo1 note S2
python3 field.py duo1 points
```

Keep both robots stationary. In Terminal 1 inspect the method for this trial only. Use the exact same robot identities and marked starting positions across all four trials.

| Trial | Method | Inspect before starting navigation |
|---|---|---|
| r01 | Joint A* | `python3 field.py duo1 inspect doors` |
| r02 | Reservation | `python3 field.py duo1 inspect reservation` |
| r03 | Parking-and-Wait | `python3 field.py duo1 inspect parking` |
| r04 | CBS | `python3 field.py duo1 inspect doors-cbs` |

**Terminal 5** starts the same navigation configuration for all four methods. Wait for both navigation stacks to activate. The plan command in Terminal 1 selects the planner.

```bash
python3 field.py duo1 nav doors
```

### Select just one trial in Terminal 1

**Joint A\***

```bash
python3 field.py duo1 plan r01 doors --both-maps
python3 field.py duo1 review r01 doors
```

**Reservation-based planning**

```bash
python3 field.py duo1 plan r02 reservation --both-maps
python3 field.py duo1 review r02 reservation
```

**Parking-and-Wait**

```bash
python3 field.py duo1 plan r03 parking --both-maps
python3 field.py duo1 review r03 parking
```

**CBS with time-expanded A\***

```bash
python3 field.py duo1 plan r04 doors-cbs --both-maps
python3 field.py duo1 review r04 doors-cbs
```

Review the route, waits and clearances for the selected method. Use the matching run command only if the review is current, the start positions have not changed and the supervisor has cleared the trial. Appending `--show` prints the commands without starting ROS or requesting motion.

| Selected trial | Request motion in Terminal 1 | Replay after the robots have stopped |
|---|---|---|
| Joint A* | `python3 field.py duo1 run r01 doors` | `python3 field.py duo1 replay r01` |
| Reservation | `python3 field.py duo1 run r02 reservation` | `python3 field.py duo1 replay r02` |
| Parking | `python3 field.py duo1 run r03 parking` | `python3 field.py duo1 replay r03` |
| CBS | `python3 field.py duo1 run r04 doors-cbs` | `python3 field.py duo1 replay r04` |

Pressing Enter alone cancels before motion. Enter the session name only to confirm an approved run. The review expires after five minutes and is single use.

**Between trials** confirm both robots have stopped and close navigation in Terminal 5. Restore A and B to their own marked positions and headings. Keep the router and localisation running. Repeat Terminal 1 from `locate --diagonal` through `points`, including both new S1 and S2 observations. Inspect the next method, restart `nav doors`, then plan and review the new trial. After a failed attempt use a fresh trial ID. Reusing the previous end poses would reverse the test.

### Compare field records

After the runs, execute this read-only comparison in the project root. List the IDs in run order, including retries.

```bash
make compare2 SESSION=duo1 TRIALS="r01 r02 r03 r04"
explorer.exe task2/results/benchmark/_physical/duo1
```

The comparison reads plans in `task2/results/field/duo1/` and execution records in `task2/results/runs/REAL_duo1_<trial>/`. It verifies session identity and reads the original records for each run. The top-level `Results/` folder retains the historical runs separately.

## Implementation notes

**CBS** uses the supplied V3.1 `task2/scripts/door_cbs.py` on the same corridor roadmap as Joint A*. The high-level search branches on conflicts between the two robots’ swept movements. The low-level time-expanded A* replans the constrained robot. A time step represents a move or a wait. The controller checks progress before releasing further movements. Both Joint A* and CBS allow independent progress when their paths permit it.

This bounded CBS variant favours nodes with fewer unresolved conflicts. It may reach its expansion limit and does not guarantee a shortest route. The four-method benchmark uses the standard V3.1 roadmap option. The separate `cbs-grid` experiment changes the waypoint spacing and release policy and is outside this comparison. The CSV columns `cbs_expanded`, `cbs_conflicts`, `cbs_low_calls` and `cbs_low_expanded` describe the search itself. They are blank for other methods. A CBS conflict found during planning is resolved before a valid plan is accepted.

The search logic in `task2/scripts/mapf_extensions.py` adapts `reservation.py` and `park_wait.py` from the supplied Task 2 archive (revision `55b7b369`). Both methods use V2.1's measured map, approved bay approaches, clearance checks and FollowPath controller. The attached project's four-connected grid and standalone simulation launches have been replaced by the existing V2.1 roadmap and runner. The target is the peer's recorded XY. The starting yaw determines the exit approach. The controller follows the final approach heading, so an exact exchange of initial yaws is outside this implementation.

- **Reservation** tries both priority orders. The first robot reserves a shortest route by edge count. Space-time A* plans the second robot's moves and waits against the entire swept segment of each reserved step. The final position stays occupied. Central edges are limited to 0.80 m to create intermediate decision points. If both priorities fail, the planner can reserve up to three initial waits for the first robot to free a shared exit.
- **Parking** searches for a temporary holding point. The first robot parks, the other crosses, then the first completes its swap. Each leg can require several straight controller commands. At most one robot moves at a time.
- **Reservation and Parking** use the existing footprint and speed checks. A new phase requires confirmation of the previous one. Planning failure stops the trial without switching to Joint A*. A bounded search can miss feasible plans.

## Verification

The four plans below used the same saved map, starting poses, headings and goals. Each passed independent route revalidation. These are planned quantities.

| Method | Combined planned length (m) | Controller phases |
|---|---:|---:|
| Joint A* | 5.025 | 5 |
| Reservation-based | 5.306 | 6 |
| Parking-and-Wait | 6.471 | 8 |
| CBS with time-expanded A* | 5.154 | 6 |

The integrated CBS paths, clearance certificates and search counters matched the V3.1 implementation across all four starting bay combinations. The three existing planners reproduced the previous example routes. The comparison also accepted a series containing the three previous offline examples and a new CBS plan.

The package passed `make check` and all 28 targeted checks in `make mapf-test`. The tests use mocked ROS interfaces and generated telemetry. No live Gazebo or hardware performance was measured here. The complete project suite retained the original 21 failures and 29 errors in this environment. Most errors involved unavailable ROS modules. The failed and errored test names were unchanged.

See [the offline comparison](Examples/Task2/Task2_Four_Planners.html). The same folder holds the four planner outputs and the CSV. Timing varies across computers and runs.
