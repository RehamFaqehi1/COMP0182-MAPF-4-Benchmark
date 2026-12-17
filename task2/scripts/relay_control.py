"""Run conflict-gated straight legs. A completed action alone never opens a gate."""

import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import FollowPath

from scripts.passing import KEYS, PEER, TRACK_M
from scripts.relay import project, track_limit
from scripts.door_lanes import CORRECTION, TRACK_RESERVE, stage_walls


def readings(node, key):
    return (node.position_stamps[key], node.odometry[key][2], node.feedback.guards[key].last_scan)


class RelayControl:
    def __init__(self, node, schedule, *, barrier=False, detours=None):
        self.node, self.route, self.barrier = node, schedule, barrier
        self.done = dict.fromkeys(KEYS, 0)
        self.working = {}
        self.confirming = {}
        self.phase_events = {}
        self.delayed = False
        self.delay_until = 0
        self.limit = track_limit(node.arrival_tolerance, not node.field_limits)
        self.worst = dict.fromkeys(KEYS, 0.0)
        self.choices = None
        if detours is not None:
            from scripts.relay import compile_relay
            from scripts.route_choice import shared_exits
            from scripts.swap_record import write_json
            if barrier or getattr(node,"door_walls",None) is None:
                raise ValueError("备选路线只在双车同场直行过门时可用")
            self.choices=[(schedule,node.paths,schedule.verify())]
            for d in detours:
                row={k:list(map(tuple,d["paths"][k])) for k in KEYS}
                alternate,certificate=compile_relay(row,schedule.minimum)
                if certificate!=d["relay"]:
                    raise ValueError("备选放行规则与复核结果不符")
                self.choices.append((alternate,row,certificate))
            shared_exits([r for r,_,_ in self.choices])
            write_json(node.trial.directory/"options.json",
                       [dict(paths=p,relay=c) for _,p,c in self.choices])

    def choose(self,positions):
        """One irreversible choice after the first verified exit, before any divergent leg."""
        from scripts.route_choice import compare,exit_lag
        from scripts.swap_record import write_json
        lag=exit_lag(self.route,self.done,positions)
        index,estimates=compare([r for r,_,_ in self.choices],lag)
        route,paths,certificate=self.choices[index]
        trial=self.node.trial
        stage=trial.directory/"plan.selected.tmp"
        write_json(stage,paths)
        stage.replace(trial.directory/"plan.json")
        trial.info["details"].update(
            relay=certificate,
            choice=dict(number=index+1,lag_s=round(lag,2),
                        estimates_s=[round(x,2) for x in estimates]))
        self.node.paths=paths
        self.route=route
        self.choices=None
        self.event("pair","choice",f"route {index+1}/{len(estimates)} B lag {lag:+.1f}s")

    def event(self, key, action, detail):
        if self.phase_events.get(key) != (action, detail):
            self.node.event(key, action, detail)
            self.phase_events[key] = action, detail
            self.node.get_logger().info(f"{key} {action} | {detail}")

    def monitor(self, positions):
        node = self.node
        if math.dist(positions["A"], positions["B"]) < 2 * node.radius + node.arrival_tolerance:
            raise RuntimeError("Relay: measured separation reserve exhausted")
        if getattr(node, "door_walls", None) is not None:
            trial = node.trial
            spare = trial.info["details"].setdefault("min_wall_m", {})
            stamp = node.clock_ns()
            if "door_tracking" not in trial.streams:
                trial.stream("door_tracking", ["t_s", "agent", "phase", "state", "x_m", "y_m",
                                               "yaw_rad", "margin_m", "goal_error_m", "half_width_m"])
            for k in KEYS:
                walls = stage_walls(node.door_walls, self.route.stops[k], self.done[k])
                margin = walls.margin(positions[k], node.headings[k])
                spare[k] = min(spare.get(k, math.inf), margin)
                i = min(self.done[k] + 1, len(self.route.phases))
                goal_error = math.dist(positions[k], self.route.stops[k][i])
                trial.streams["door_tracking"].writerow([
                    trial.seconds(stamp), k, i, trial.states[k], *positions[k],
                    node.headings[k], margin, goal_error, getattr(walls, "half", "")])
                if margin < TRACK_RESERVE:
                    raise RuntimeError(
                        f"{k} door margin {margin:.4f} m at phase {i}, yaw {node.headings[k]:+.3f}"
                    )
        anchors = {}
        for k in KEYS:
            if k in self.working or k in self.confirming:
                anchors[k] = project(positions[k], self.route.segment(k, self.done[k]))
            else:
                anchors[k] = self.route.stops[k][self.done[k]]
        limit = self.limit
        if not node.field_limits:
            # The course grid has wide approach lanes. Share only the *extra*
            # distance available at the current projections. The original
            # 35 mm cap still applies at a 50 cm pinch. Physical stays fixed.
            excess = max(0.0, math.dist(*anchors.values()) - 0.50)
            limit = min(TRACK_M, self.limit + excess / 2)
        for k in KEYS:
            if k in self.working or k in self.confirming:
                error = math.dist(positions[k], anchors[k])
                self.worst[k] = max(self.worst[k], error)
                if error > limit:
                    raise RuntimeError(f"Relay: {k} left segment by {error:.3f} m")
            elif math.dist(positions[k], self.route.stops[k][self.done[k]]) > node.arrival_tolerance:
                raise RuntimeError(f"Relay: {k} left hold at {self.done[k]}")
            elif self.done[k] and (node.odometry[k][1] > 0.02 or node.odometry[k][3] > 0.05):
                raise RuntimeError(f"Relay: {k} moved during a hold")

    def send(self, jobs):
        node = self.node
        requests = {}
        for k, points in jobs.items():
            goal = FollowPath.Goal()
            goal.path = node.path(points)
            goal.controller_id, goal.goal_checker_id = "FollowPath", "goal_checker"
            if getattr(node, "door_walls", None) is not None:
                from scripts.door_lanes import movement_bounds
                if self.done[k] == movement_bounds(self.route.stops[k])[1]:
                    goal.goal_checker_id = "bay_stop"
            future = node.path_clients[k].send_goal_async(goal)
            node.pending.append(future)
            requests[k] = future
            self.working[k] = None  # monitored from the instant of submission
            i = self.done[k]
            self.event(k, "move", f"{i + 1} after {PEER[k]} {self.done[PEER[k]]}")
        node.wait(lambda: not node.pending, 4, "relay path acceptance", monitor=True)
        for k, future in requests.items():
            handle = future.result()
            if not handle.accepted:
                raise RuntimeError(f"Relay: {k} FollowPath rejected")
            self.working[k] = handle, handle.get_result_async(), node.clock_ns()

    def results(self):
        node = self.node
        for k, (handle, future, sent) in list(self.working.items()):
            if node.clock_ns() - sent > 150e9:
                raise RuntimeError(f"Relay: {k} action timed out")
            if not future.done():
                continue
            status = future.result().status
            if status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"Relay: {k} FollowPath failed ({status})")
            node.handles.remove(handle)
            del self.working[k]
            self.confirming[k] = node.clock_ns(), readings(node, k)
            self.event(k, "verify", str(self.done[k] + 1))
        for k, (stamp, last) in list(self.confirming.items()):
            point = self.route.stops[k][self.done[k] + 1]
            if node.clock_ns() - stamp > 6e9:
                raise RuntimeError(f"Relay: {k} no fresh stop at phase {self.done[k] + 1}")
            if node.settled_at({k: point}) and all(x > y for x, y in zip(readings(node, k), last)):
                del self.confirming[k]
                self.done[k] += 1
                self.event(k, "arrived", str(self.done[k]))

    def release(self):
        # Decide against one snapshot. A delay is only an experimental
        # *additional* hold. Neither a delay nor a timeout grants permission.
        node = self.node
        n = len(self.route.phases)
        jobs = {}
        for k in KEYS:
            i = self.done[k]
            if i == n:
                self.event(k, "parked", str(n))
                continue
            if k in self.working or k in self.confirming:
                continue
            if not self.route.enabled(k, self.done):
                self.event(k, "wait", f"{i + 1} needs {PEER[k]} {self.route.needs[k][i]}")
                continue
            points = self.route.segment(k, i)
            if points[0] == points[1]:
                self.done[k] += 1
                self.event(k, "hold_done", str(i + 1))
                continue
            first, last = self.route.phases[i]
            if k == "B" and node.delay_b_step is not None and first <= node.delay_b_step <= last:
                if not self.delayed:
                    self.delay_until = node.clock_ns() + round(node.delay_seconds * 1e9)
                    self.event("B", "delay", f"{node.delay_seconds:g} s before step {first}")
                    self.delayed = True
                if node.clock_ns() < self.delay_until:
                    continue
            if self.barrier and node.clock_ns() < self.delay_until:
                continue
            jobs[k] = points
        if jobs:
            if any(not node.settled_at({k: points[0]}) for k, points in jobs.items()):
                return
            if getattr(node, "door_walls", None) is not None:
                from scripts.door_lanes import DRIFT_ANGLE, aligned_start, angle, correction_limit, inner_leg

                live = node.positions()
                if live is None:
                    raise RuntimeError("无法核对门口朝向和位置")
                for k, (_, goal) in jobs.items():
                    i = self.done[k]
                    stops = self.route.stops[k]
                    from scripts.door_lanes import movement_bounds
                    begin,end = movement_bounds(stops)
                    inner_out = inner_leg(*stops[begin:begin+2])
                    inner_in = inner_leg(*stops[end:end+2])
                    turning = (i == begin+1 and inner_out) or (i == end and inner_in)
                    if i not in (begin, end) and not turning and not (i == end-1 and inner_in):
                        continue
                    if turning and not node.door_walls.turn_room(live[k], .002):
                        raise RuntimeError(k + " 房内实时转身净距不足，重新定位和规划")
                    walls = stage_walls(node.door_walls, stops, i)
                    minimum = TRACK_RESERVE
                    if i == begin:
                        yaw = node.headings[k]
                        offset = math.remainder(angle(live[k], goal) - yaw, math.tau)
                        if not math.isfinite(offset):
                            raise RuntimeError(k + " 门口朝向无效，请重新定位")
                        if not aligned_start(walls, live[k], goal, yaw):
                            spare = walls.margin(live[k], yaw)
                            limit = math.radians(60) if inner_out else correction_limit(node.door_walls, live[k])
                            cause = "角度超限" if abs(offset) > limit + 1e-12 else "纠偏空间不足"
                            raise RuntimeError(f"{k} 车头偏离出口，{cause}，需转 {math.degrees(offset):+.1f}°，"
                                               f"当前车身额外净距 {100*spare:.1f} cm。重新定位和规划")
                        if abs(offset) > DRIFT_ANGLE + 1e-12:
                            minimum = CORRECTION
                        self.event(k, "exit_heading", f"{math.degrees(offset):+.2f} deg")
                    spare = walls.line(live[k], goal)
                    if not spare > minimum:
                        raise RuntimeError(f"{k} 门口直线余量不足（{100*spare:.1f} cm），重新定位和规划")
            self.send(jobs)

    def run(self):
        node = self.node
        node.prepare()
        node.monitor = self.monitor
        node.trial.info["details"]["max_track_error_m"] = self.worst
        n = max(len(s.phases) for s,_,_ in self.choices) if self.choices else len(self.route.phases)
        deadline = time.monotonic() + 60 * max(8, n) + node.delay_seconds
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            if time.monotonic() > deadline or not rclpy.ok():
                raise RuntimeError("Relay supervisor timeout")
            positions = node.check_motion()
            if positions is None:
                continue
            self.results()
            if not node.feedback.good():
                continue
            if self.choices and any(self.done.values()):
                self.choose(positions)
                # Re-read all motion/feedback checks before dispatch after file I/O.
                continue
            self.release()
            if all(i == len(self.route.phases) for i in self.done.values()):
                if not node.settled_at({k: self.route.stops[k][-1] for k in KEYS}):
                    raise RuntimeError("Relay lost final stop confirmation")
                node.finish_ns = node.clock_ns()
                node.trial.sample(node.finish_ns, positions)
                node.get_logger().info(
                    f"Both relay stops verified | {node.trial.seconds(node.finish_ns):.2f} s"
                )
                return
        raise RuntimeError("Relay interrupted")
