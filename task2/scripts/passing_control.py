"""Two independent Nav2 actions. Only measured progress can unlock the exits."""

import math

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import FollowPath

from scripts.passing import Crossing, KEYS, PEER


class PassingControl:
    def __init__(self, node, routes, strategy, delay):
        self.node, self.routes, self.strategy = node, routes, strategy
        if strategy == "rolling" and not node.using_sim_time:
            raise ValueError("Rolling preemption is a SIM experiment")
        self.crossing = Crossing(routes, node.radius, barrier=strategy == "barrier",
                                 confirm=(not node.using_sim_time or
                                          node.trial.info["details"].get("confirm_release", False)))
        self.delay = delay
        self.states = dict.fromkeys(KEYS, "start")
        self.actions = {}
        self.settling = {}

    def state(self, key, state, detail=""):
        self.states[key] = state
        self.node.event(key, state, detail)
        self.node.get_logger().info(f"{key}: {state} {detail}".rstrip())

    def send(self, jobs):
        """Collect every accepted handle, even during a paired rejection."""
        node = self.node
        requests = {}
        previous = {}
        for k, (state, points) in jobs.items():
            if k in self.actions:
                if self.strategy != "rolling" or not self.crossing.open or state != "exit":
                    raise RuntimeError("Unexpected action handover")
                previous[k] = self.actions[k]
            goal = FollowPath.Goal()
            goal.path = node.path(points)
            if state == "entry":
                # Settle facing the next leg, independent of small grid kinks.
                # RPP can rotate at the bay instead of cutting across the exit.
                a, b = self.routes[k][1][:2]
                yaw = math.atan2(b[1] - a[1], b[0] - a[0])
                rotation = goal.path.poses[-1].pose.orientation
                rotation.z, rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            goal.controller_id, goal.goal_checker_id = "FollowPath", "goal_checker"
            future = node.path_clients[k].send_goal_async(goal)
            node.pending.append(future)
            requests[k] = future
            self.state(k, state)
        node.wait(lambda: not node.pending, 4, "passing path acceptance", monitor=True)
        for k, future in requests.items():
            handle = future.result()
            if not handle.accepted:
                raise RuntimeError(f"{k}: FollowPath rejected")
            self.actions[k] = (handle, handle.get_result_async(), node.clock_ns())
        for k, (handle, result, _) in previous.items():
            # Nav2's Humble controller terminates the previous FollowPath
            # when it takes the new path. Retain both handles until confirmed.
            node.wait(result.done, 2, f"{k} path handover", monitor=True)
            status = result.result().status
            if status not in (GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED):
                raise RuntimeError(f"{k}: unexpected previous path status {status}")
            node.handles.remove(handle)
            node.event("pair", "handover", f"{k}: new path accepted, previous status {status}")

    def update_results(self):
        node = self.node
        for k, (handle, result, sent) in list(self.actions.items()):
            if node.clock_ns() - sent > 150e9:
                raise RuntimeError(f"{k}: FollowPath timed out")
            if not result.done():
                continue
            if result.result().status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"{k}: {self.states[k]} action failed ({result.result().status})")
            node.handles.remove(handle)
            del self.actions[k]
            self.settling[k] = node.clock_ns()

        for k, since in list(self.settling.items()):
            entry = self.states[k] == "entry"
            target = self.routes[k][0 if entry else 1][-1]
            if node.settled_at({k: target}):
                self.state(k, "wait" if entry else "parked", "pose + odometry confirmed")
                del self.settling[k]
            elif node.clock_ns() - since > 6e9:
                raise RuntimeError(f"{k}: action ended but pose or velocity failed confirmation")

    def run(self):
        node = self.node
        node.monitor = lambda pos: self.crossing.check(pos, self.states)
        node.prepare()
        start = node.trial.start_ns
        if self.delay:
            self.state("B", "delay", f"{self.delay:g} s at start in SIM")
        jobs = {k: ("entry", self.routes[k][0]) for k in KEYS if self.states[k] == "start"}
        self.send(jobs)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            positions = node.check_motion()
            if positions is None:
                continue
            if not node.feedback.good():
                if not self.crossing.open and self.crossing.proposed_ns is not None:
                    self.crossing.withdraw()
                    node.event("pair", "withdraw", "scan check no longer ready")
                continue
            self.update_results()
            if all(s == "parked" for s in self.states.values()):
                if not node.settled_at({k: self.routes[k][1][-1] for k in KEYS}):
                    raise RuntimeError("Lost final stop confirmation")
                node.finish_ns = node.clock_ns()
                node.trial.sample(node.finish_ns, positions)
                node.get_logger().info(
                    f"Both goals confirmed | {node.trial.seconds(node.finish_ns):.2f} s | "
                    f"minimum sampled TF separation {node.minimum_separation_m:.3f} m")
                return
            if node.clock_ns() - start > (300 + self.delay) * 1e9:
                raise RuntimeError("Passing timeout")
            if self.states["B"] == "delay" and node.clock_ns() - start >= self.delay * 1e9:
                self.send({"B": ("entry", self.routes["B"][0])})
                continue
            was_open = self.crossing.open
            stamps = None
            if not was_open and self.crossing.confirm:
                stamps = {k: (node.position_stamps[k], node.odometry[k][2],
                              node.feedback.guards[k].last_scan) for k in KEYS}
            proposal = self.crossing.proposed_ns
            if not self.crossing.permit(positions, self.states,
                                        now_ns=node.get_clock().now().nanoseconds, samples=stamps):
                if (self.crossing.proposed_ns is not None and
                        node.get_clock().now().nanoseconds - self.crossing.proposed_ns > 2_000_000_000):
                    raise RuntimeError("Release confirmation missing. Check both robot clocks and feedback")
                if proposal is None and self.crossing.proposed_ns is not None:
                    node.event("pair", "propose", "geometry clear, awaiting new TF, odom and scan from both")
                if proposal is not None and self.crossing.proposed_ns is None:
                    node.event("pair", "withdraw", "geometry changed")
                continue
            if not was_open and stamps is not None:
                age_ms = {k: [round((s-proposal)/1e6, 1) for s in self.crossing.proofs[k]] for k in KEYS}
                node.event("pair", "confirm", f"TF/odom/scan ms after proposal {age_ms}")
            if not was_open:
                detail = ", ".join(
                    f"{k} {self.states[k]} ({math.dist(positions[k], self.routes[k][0][-1]):.3f} m to bay)"
                    for k in KEYS)
                node.event("pair", "release", detail)
                node.get_logger().info(f"Passage clear: {detail}")
            jobs = {k: ("exit", self.routes[k][1]) for k in KEYS if self.states[k] == "wait"}
            if not was_open and self.strategy == "rolling":
                for k, (_, result, _) in self.actions.items():
                    if (self.states[k] == "entry" and not result.done()
                            and math.dist(positions[k], self.routes[k][0][-1]) >= 0.10):
                        safe_tail = self.crossing.gates[PEER[k]].after
                        jobs[k] = ("exit", safe_tail + self.routes[k][1][1:])
            if jobs:
                self.send(jobs)
        raise RuntimeError("ROS shutdown during swap")
