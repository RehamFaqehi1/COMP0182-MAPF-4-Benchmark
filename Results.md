# Physical trial results · 16 December 2026

[Open the trajectory replay](Results/Replay.html) after extracting the ZIP. In a desktop browser, select **找水果** for the fruit searches or **双车换位** for the swap, then press **播放** to play. The replay uses recorded poses.

These four successful trials come from the original field archive. The morning records identify session `s4`, and the afternoon records identify V2. **Physical validation of the V2.1 code in this folder remains unconfirmed.** The selection excludes unsuccessful attempts, so it cannot establish a success rate.

## Task 1 · Fruit search

Each robot read the banana, apple and strawberry markers in order before parking in the target room. Timing starts at the mission preflight check.

| Start (UTC) | Robot | Target | Duration (s) | Estimated final error (cm) | Records |
|---|---|---|---:|---:|---|
| 09:40 | `tb_112` | Apple | 178.943 | 3.03 | [Session s4](Results/Task1-0940-112/mission.json) · [Track](Results/Task1-0940-112/track.csv) |
| 09:52 | `tb_112` | Strawberry | 143.515 | 1.76 | [Session s4](Results/Task1-0952-112/mission.json) · [Track](Results/Task1-0952-112/track.csv) |
| 15:16 | `tb_111` | Strawberry | 136.015 | 3.84 | [V2](Results/Task1-1516-111-V2/mission.json) · [Track](Results/Task1-1516-111-V2/track.csv) |

## Task 2 · Diagonal swap

In V2 trial `r02`, `tb_111` moved from the lower right to the upper left while `tb_116` travelled in the opposite direction. The `doors` strategy completed the swap in **165.205 s**. The smallest estimated centre-to-centre distance was **56.24 cm** at 66.07 s.

| Robot | Distance travelled (m) | Estimated final error (cm) |
|---|---:|---:|
| A · `tb_111` | 3.066 | 1.16 |
| B · `tb_116` | 3.086 | 0.79 |

[Summary](Results/Task2-r02-V2/summary.json) · [Planned paths](Results/Task2-r02-V2/plan.json) · [Position samples](Results/Task2-r02-V2/tf.csv) · [Event log](Results/Task2-r02-V2/events.csv)

The team helped verify initial localisation for both afternoon trials and adjusted the starting position of `tb_116` before dispatch. The reported distances and final position errors come from localisation estimates. Centre-to-centre distance measures separation between the robots and does not measure wall clearance.

## Source files

[Results](Results/) contains the original files from `COMP0182-20261216-field-success.zip`. To check the field records from the project root, run `(cd Results && sha256sum -c SHA256SUMS.txt)`. The original project checksum list covers the supplied V2.1 source files.
