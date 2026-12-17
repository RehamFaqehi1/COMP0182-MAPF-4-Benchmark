# Gazebo simulation results

These summaries cover seven selected successful trials. The tables and JSON files use the recorded console verdicts. They exclude earlier failed attempts, so they cannot establish success rates. The original trajectory samples and replays remain separate from these summaries.

## Task 1 · Fruit search

The robot started in bay A2 and read markers 42, 7 and 23 in order. It reached the requested room in all three selected runs on 16 December 2026.

| Target | Room | Gazebo time (s) | Travel (m) | Final XY error (cm) | Run folder |
| --- | ---: | ---: | ---: | ---: | --- |
| Apple | 3 | 133.6 | 3.300 | 2.28 | [GAZEBO-search-ytyqxgvp](../../task1/results/GAZEBO-search-ytyqxgvp/) |
| Banana | 2 | 150.7 | 3.724 | 3.17 | [GAZEBO-search-osxq33z1](../../task1/results/GAZEBO-search-osxq33z1/) |
| Strawberry | 1 | 168.6 | 4.594 | 5.19 | [GAZEBO-search-au7tcxn9](../../task1/results/GAZEBO-search-au7tcxn9/) |

[PDF report](Task1/Task1_Results.pdf) · [Metrics CSV](Task1/Task1_Results.csv) · [Interactive HTML](Task1/Task1_Results.html) · [Console summaries](Task1/terminal_summaries.json)

To display recorded routes, open the HTML file locally and select the folder containing the three original run directories.

## Task 2 · Two-robot swap

All four trials used the `swap_v3` simulation profile and map fingerprint `c55b64429fea` on 17 December 2026. Robot A started at (−0.4423, −0.9518) m and B at (−0.8250, 1.0821) m. Each robot aimed for the other robot’s starting position.

| Planner | Planning (wall s) | Execution (sim s) | Mean swap error (cm) | Max swap error (cm) | Min wall margin (cm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reservation-based | **5.17** | **94.9** | 2.53 | 3.41 | 6.05 |
| Joint A* | 8.97 | 99.2 | **2.15** | **2.81** | **6.39** |
| CBS | 6.17 | 124.2 | 2.29 | 3.53 | 5.71 |
| Parking-and-Wait | 5.98 | 201.2 | 2.63 | 2.90 | 5.37 |

[PDF comparison](Task2/Task2_MAPF_swap1.pdf) · [Comparison CSV with run IDs](Task2/swap1_summary.csv) · [Console summaries and phase actions](Task2/terminal_summaries.json)

Reservation-based planning completed the swap 4.3 simulated seconds sooner than Joint A*. Joint A* had the smallest mean swap error. Parking-and-Wait moved one robot at a time over eight phases. These observations cover one run per planner. Live costmaps varied slightly, and the planners used different rules for releasing each move.

- **Planning** measures the planner call on the host. **Execution** measures elapsed Gazebo time until both robots stopped.
- **Swap error** measures each robot’s final distance from its peer’s observed start. The benchmark’s goal error uses each planned endpoint, so the two measures can differ.
- **Wall margin** is the smallest sampled clearance between a padded footprint and a simulated wall. The distance between robots requires the recorded trajectories.

With the original benchmark folders under `task2/results/benchmark/swap1/`, run `make compare2 SERIES=swap1` from the project root. The command checks measured starts, headings and goals, then writes `comparison.html` and `comparison.csv` in that series folder. Use the eligible rows for the run IDs in the comparison CSV above.
