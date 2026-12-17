"""Run a validated two-robot schedule with Nav2 FollowPath."""

import argparse
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import rclpy
import yaml
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dispatch import FollowPathRunner
from exercises.supplied.paths import position_at
from native_schedule import arrival_tolerance_m, physical_phases
from scripts.passing import ARRIVE_M, KEYS, PEER, SPARE_M, distance_to, later_stop_lines, short_correction
from scripts.passing_plan import cleared_map, map_data, read_cbs, read_plan
from scripts.swap_feedback import SwapFeedback
from scripts.feedback import Stationary
from scripts.relay import compile_relay, planned_gap
from scripts.sim_faults import FAULTS, SimFault
from planning_case import DEFAULT_CASE, DEFAULT_MAP, load_case
from real_robots import real_robot_names
from schedule_io import footprint_radius, read_schedule
from sim_inputs import NAMES
from swap_record import Trial

GOAL_TOLERANCE = "goal_checker.xy_goal_tolerance"
TURN_ANGLE = "FollowPath.rotate_to_heading_min_angle"
NAV_GOAL_TOLERANCE_M = 0.03
ARRIVAL_TOLERANCE_M = 0.05
MAPF_EXTENSIONS = ("reservation", "parking")
DOOR_PLANNERS = ("doors", "doors_sync", "doors_cbs", *MAPF_EXTENSIONS)


class ScheduleExecution(FollowPathRunner):
    """Release each simultaneous move only after both robots finish the previous step."""

    def __init__(
        self, world_paths, *, robot_names=None, use_sim_time=True,
        arrival_tolerance=ARRIVAL_TOLERANCE_M, phases=None, delay_b_step=None, delay_seconds=3.0,
        test_field=False,
    ):
        super().__init__(
            "lab8_schedule_execution", world_paths, footprint_radius(),
            robot_names=robot_names, use_sim_time=use_sim_time,
        )
        self.field_limits = not use_sim_time or test_field
        self.arrival_tolerance = arrival_tolerance
        self.nav_goal_tolerance = min(NAV_GOAL_TOLERANCE_M, 0.7 * arrival_tolerance)
        self.phases = phases if phases is not None else (
            (step, step) for step in range(1, max(map(len, self.paths.values())))
        )
        self.delay_b_step = delay_b_step
        self.delay_seconds = delay_seconds
        self.holding = {}
        self.original_tolerances = {}
        self.minimum_separation_m = math.inf
        self.trial = None
        self.finish_ns = None
        self.monitor = None
        self.feedback = None
        self.fault = None
        self.ground_truth = None
        self.fine_grid = None
        self.test_short = False
        self.stops = {k: Stationary() for k in self.robot_names}

    def clock_ns(self):
        return self.get_clock().now().nanoseconds if self.using_sim_time else time.monotonic_ns()

    def odom_callback(self, key):
        accept = super().odom_callback(key)

        def receive(message):
            if self.fault is None or self.fault.odometry(key, message):
                accept(message)
                if self.field_limits and key in self.odometry:
                    _, speed, stamp, turn, _ = self.odometry[key]
                    self.stops[key].update(stamp, speed, turn)

        return receive

    def observe_simulation(self, topic="/lab8_observer/model_states"):
        """Gazebo poses are logged only. Control uses TF, odometry and scans."""
        from gazebo_msgs.msg import ModelStates
        from rclpy.qos import qos_profile_sensor_data

        def record(message):
            positions = {}
            for key, name in self.robot_names.items():
                if name not in message.name:
                    return
                p = message.pose[message.name.index(name)].position
                positions[key] = (p.x, p.y)
            self.ground_truth = self.clock_ns()
            self.trial.sample(self.ground_truth, positions, source="gazebo")
            if getattr(self, "record_gazebo", None) and self.trial.start_ns is not None:
                self.record_gazebo(self.trial.seconds(self.ground_truth), message)

        self.create_subscription(ModelStates, topic, record, qos_profile_sensor_data)

    def event(self, key, action, detail=""):
        self.trial.event(self.clock_ns(), key, action, detail)

    def parameter_reply(self, client, request):
        self.wait(client.service_is_ready, 5, client.srv_name)
        response = client.call_async(request)
        self.wait(response.done, 5, client.srv_name)
        return response.result()

    def set_tolerance(self, client, value, name=GOAL_TOLERANCE):
        parameter = Parameter(name, value=value)
        response = self.parameter_reply(
            client, SetParameters.Request(parameters=[parameter.to_parameter_msg()])
        )
        result, = response.results
        if not result.successful:
            raise RuntimeError(f"{client.srv_name} rejected {name}: {result.reason}")

    def prepare_controllers(self):
        # Use a goal tolerance small enough to distinguish consecutive planned points.
        speeds = self.trial.info["details"]["controller_mps"] = {}
        if self.trial.info["strategy"] in (*DOOR_PLANNERS, "relay_map", "relay_map_sync") or (
                "relay" in self.trial.info["details"] and self.field_limits):
            # Leave more room for the next AMCL update while a peer passes.
            # Arrival, holding and departure checks keep their old bounds.
            self.nav_goal_tolerance = min(self.nav_goal_tolerance, .52*self.arrival_tolerance)
        doors = getattr(self, "door_walls", None) is not None
        if doors:
            # Aim closer to the pivot so a localisation update during the
            # turn has room inside the unchanged tracking envelope.
            self.nav_goal_tolerance = min(self.nav_goal_tolerance, .010)
            self.trial.info["details"]["pivot_goal_m"] = self.nav_goal_tolerance
        for name in self.robot_names.values():
            endpoint = f"/{name}/controller_server"
            getter = self.create_client(GetParameters, f"{endpoint}/get_parameters")
            setter = self.create_client(SetParameters, f"{endpoint}/set_parameters")
            names = [GOAL_TOLERANCE, "FollowPath.desired_linear_vel"]
            if doors:
                names += ["goal_checker_plugins", "bay_stop.xy_goal_tolerance", "bay_stop.yaw_goal_tolerance",
                          "goal_checker.yaw_goal_tolerance"]
            response = self.parameter_reply(getter, GetParameters.Request(names=names))
            original, speed = response.values[:2]
            if doors:
                # Catch stale/ordinary nav windows before either car departs.
                plugins, xy, yaw, pivot = response.values[2:]
                if (not {"goal_checker", "bay_stop"}.issubset(plugins.string_array_value)
                        or not math.isclose(pivot.double_value, math.pi)
                        or not 0 < xy.double_value <= .020 or not 0 < yaw.double_value <= .10):
                    raise RuntimeError(f"{endpoint}: 请先停稳，退出旧导航并用本场 nav doors 重新启动")
                self.trial.info["details"]["pivot_yaw_rad"] = pivot.double_value
                self.trial.info["details"].setdefault("bay_stop", {})[name] = {
                    "xy_m": xy.double_value, "yaw_rad": yaw.double_value}
            if speed.type != Parameter.Type.DOUBLE.value or not 0 < speed.double_value <= 0.25:
                raise RuntimeError(f"{endpoint}: verify the configured course speed")
            if doors:
                from scripts.door_lanes import MAX_SPEED
                if speed.double_value > MAX_SPEED + 1e-6:
                    raise RuntimeError(f"{endpoint}: doors requires speed <= {MAX_SPEED} m/s")
            speeds[name] = speed.double_value
            if not self.using_sim_time:
                limit = float(os.environ.get("LAB8_REAL_SPEED", "0.12"))
                if not 0.03 <= limit <= .25 or speed.double_value > limit + 1e-6:
                    raise RuntimeError(f"{endpoint}: restart laptop make nav with the approved REAL_SPEED")
            if original.type != Parameter.Type.DOUBLE.value:
                raise RuntimeError(f"{endpoint} is missing its position tolerance")
            self.original_tolerances[setter, GOAL_TOLERANCE] = original.double_value
            self.set_tolerance(setter, self.nav_goal_tolerance)
            if "relay" in self.trial.info["details"]:
                # Finish the pivot before translating. With a wide heading
                # deadband RPP can already be cutting into the next lane.
                angle, = self.parameter_reply(getter, GetParameters.Request(names=[TURN_ANGLE])).values
                if angle.type != Parameter.Type.DOUBLE.value or not 0 < angle.double_value <= math.pi:
                    raise RuntimeError(f"{endpoint} is missing its turn threshold")
                limit = math.radians(4) if doors else .25
                if angle.double_value > limit:
                    self.original_tolerances[setter, TURN_ANGLE] = angle.double_value
                    self.set_tolerance(setter, limit, TURN_ANGLE)

    def restore_controllers(self):
        success = True
        for (client, name), original in self.original_tolerances.items():
            try:
                self.set_tolerance(client, original, name)
            except RuntimeError as error:
                self.get_logger().error(f"Could not restore controller tolerance: {error}")
                success = False
        return success

    def check_motion(self):
        positions = super().check_motion()
        if positions is None:
            return
        separation = math.dist(positions["A"], positions["B"])
        self.minimum_separation_m = min(self.minimum_separation_m, separation)
        self.trial.sample(self.clock_ns(), positions)
        self.feedback.inspect(positions)
        if self.monitor is not None:
            self.monitor(positions)
        for name, target in self.holding.items():
            if math.dist(positions[name], target) > self.arrival_tolerance:
                raise RuntimeError(f"Robot {name} left its waiting position")
        return positions

    def settled_at(self, targets):
        positions = self.positions()
        if positions is None or not self.fresh_odometry() or not self.feedback.good():
            return False
        return all(
            math.dist(positions[name], target) <= self.arrival_tolerance
            and self.odometry[name][1] <= 0.02
            and self.odometry[name][3] <= 0.05
            and (not self.field_limits or self.stops[name].confirmed())
            for name, target in targets.items()
        )

    def delay_b(self, previous):
        self.holding = previous
        self.event("A", "wait", "scheduled wait")
        self.event("B", "delay", f"{self.delay_seconds:g} s")
        release_at = self.get_clock().now().nanoseconds + round(self.delay_seconds * 1e9)
        self.get_logger().info(
            f"Delaying robot B at step {self.delay_b_step} for {self.delay_seconds:g} simulation seconds"
        )
        self.wait(
            lambda: self.get_clock().now().nanoseconds >= release_at and self.settled_at(previous),
            max(15.0, 4 * self.delay_seconds),
            "B delay",
            monitor=True,
        )

    def prepare(self):
        self.preflight()
        self.prepare_controllers()
        self.feedback.preflight()
        previous = {name: path[0] for name, path in self.paths.items()}
        self.wait(lambda: self.settled_at(previous), 5, "both planned starts", monitor=True)
        for name, points in self.paths.items():
            if any(point != points[0] for point in points[1:]):
                self.path_publishers[name].publish(self.path(points))

        self.trial.start_ns = self.clock_ns()
        self.trial.sample(self.trial.start_ns, self.positions())
        return previous

    def settle_step(self, stage, targets, moving):
        label = f"both robots settled at step {stage}"
        try:
            self.wait(lambda: self.settled_at(targets), 6, label, monitor=True)
            return
        except RuntimeError as exc:
            # Never try to fix a sensor fault, rejected action or missing result.
            if (self.fine_grid is None or not self.using_sim_time or
                    str(exc) != f"Timed out: {label}" or self.handles or self.pending):
                raise
        confirm_stop(self, monitor=True)
        positions = self.positions()
        if positions is None or not self.fresh_odometry() or not self.feedback.good():
            raise RuntimeError("No fresh pose for endpoint correction")
        self.feedback.inspect(positions)
        job = short_correction(self.fine_grid, positions, targets, moving, self.radius)
        if not job or not self.feedback.good():
            raise RuntimeError(f"Step {stage}: no isolated endpoint correction available")
        key, segment = job
        self.fine_grid = None  # at most one such adjustment in the entire trip
        peer = PEER[key]
        self.holding = {peer: targets[peer]}

        def monitor(pos):
            if (math.dist(pos[key], pos[peer]) < 2*self.radius + SPARE_M
                    or distance_to(pos[key], segment) > ARRIVE_M):
                raise RuntimeError("Left the short correction corridor")

        self.monitor = monitor
        self.event("pair", "adjust", f"{key} step {stage}, {math.dist(*segment):.3f} m")
        self.event(peer, "wait", stage)
        self.phase({key: segment})
        self.wait(lambda: self.settled_at(targets), 6, label, monitor=True)
        self.event("pair", "adjusted", stage)
        self.monitor = None

    def run(self):
        previous = self.prepare()
        for first_step, last_step in self.phases:
            stage = str(last_step) if first_step == last_step else f"{first_step}–{last_step}"
            targets = {
                name: position_at(path, last_step) for name, path in self.paths.items()
            }
            moving = {
                name: (previous[name], point)
                for name, point in targets.items() if point != previous[name]
            }
            holding = {name: point for name, point in targets.items() if name not in moving}
            if first_step == self.delay_b_step:
                self.delay_b(previous)
            self.holding = holding
            if not self.using_sim_time:
                # Real schedules may merge consecutive straight cells. Check the
                # approach to each new stop against the surveyed phase as well.
                def check_phase(positions):
                    if math.dist(*[positions[k] for k in KEYS]) < 2*self.radius + self.arrival_tolerance:
                        raise RuntimeError("Physical separation reserve exhausted")
                    for k, segment in moving.items():
                        if distance_to(positions[k], segment) > self.arrival_tolerance + .025:
                            raise RuntimeError(f"{k}: deviated from the surveyed step segment")
                self.monitor = check_phase
            for key in targets:
                self.event(key, "move" if key in moving else "wait", stage)
            self.get_logger().info(
                f"Step {stage}: move {', '.join(moving) or 'none'} | wait {', '.join(holding) or 'none'}"
            )
            if moving:
                requested = moving
                if first_step == 1 and self.test_short:
                    # Explicit stress test only. The original endpoint remains
                    # the acceptance target and is retained in plan.json.
                    src, dst = moving["A"]
                    d = math.dist(src, dst)
                    short = tuple(x + .052*(y-x)/d for x, y in zip(dst, src))
                    requested = dict(moving, A=(src, short))
                    self.event("pair", "inject", "SIM: A first requested stop 0.052 m short")
                self.phase(requested)
            self.settle_step(stage, targets, moving)
            positions = self.positions()
            actual = ", ".join(f"{name}=({x:.3f}, {y:.3f})" for name, (x, y) in positions.items())
            self.get_logger().info(f"Step {stage} confirmed at {actual}")
            previous = targets

        self.finish_ns = self.clock_ns()
        self.trial.sample(self.finish_ns, self.positions())
        duration = self.trial.seconds(self.finish_ns)
        self.get_logger().info(
            f"PASS: both robots completed the step schedule | "
            f"time={duration:.3f} s | minimum sampled separation={self.minimum_separation_m:.3f} m"
        )


def simulation_settings(args):
    case = load_case(args.map, args.case)
    paths = read_schedule(args.schedule, case)
    step = args.delay_b_step
    if getattr(args, "coordination", None) in ("relay_map", "relay_map_sync"):
        # Use the same verified CBS endpoints, but compute a metric route
        # over the prepared full-size map. This is a different planner.
        from scripts.relay_plan import plan, validate
        grid, _ = cleared_map(args.map)
        start = {k:case.grid.cell_to_map(p[0]) for k,p in paths.items()}
        goal = {k:case.grid.cell_to_map(p[-1]) for k,p in paths.items()}
        metric, cert, stats = plan(grid, start, goal, footprint_radius(), 50000)
        if validate(grid, metric, footprint_radius()) != cert:
            raise ValueError("Metric schedule certificate changed")
        if step is not None and (step != 1 or metric["B"][0] == metric["B"][1]
                                 or not 0 < args.delay_seconds <= 60):
            raise ValueError("Only B's initial departure can be delayed on this metric exercise")
        print(f"Metric pivot plan, same task endpoints | {stats} | {cert['swept_m']:.3f} m")
        return dict(world_paths=metric, delay_b_step=step, delay_seconds=args.delay_seconds)
    if step is not None:
        if step < 1 or step >= len(paths["B"]):
            raise ValueError("Choose an arrival step on robot B's route for the delay")
        if (
            position_at(paths["A"], step - 1) != position_at(paths["A"], step)
            or paths["B"][step - 1] == paths["B"][step]
        ):
            raise ValueError("Choose a step where B moves and A is scheduled to wait")
        if not math.isfinite(args.delay_seconds) or args.delay_seconds <= 0:
            raise ValueError("--delay-seconds must be finite and positive")

    world_paths = {
        name: [case.grid.cell_to_map(cell) for cell in cells]
        for name, cells in paths.items()
    }
    return {
        "world_paths": world_paths, "delay_b_step": step, "delay_seconds": args.delay_seconds,
    }


def physical_settings(args):
    names = real_robot_names(args.robots_file)
    if len(names) != 2:
        raise ValueError("A physical swap requires two allocated robot namespaces")
    radius = footprint_radius()
    robot_names = dict(zip(NAMES, names, strict=True))
    physical_paths, cell_size, data, raw = read_cbs(args.real_plan, args.map, robot_names, args.swap,
                                                     include_plan=True)
    world_paths = {key: physical_paths[name] for key, name in robot_names.items()}
    method = data.get("planner","cbs")
    if method in ("doors_cbs", *MAPF_EXTENSIONS) and (
            raw is None or "detours" in data or "both_maps" not in data.get("search", {})):
        raise ValueError("Extension plans require both live costmaps and a single verified route")
    if method == "doors_cbs" and (data.get("solver") != "cbs" or not data["search"].get("cbs")):
        raise ValueError("Door CBS execution requires its reviewed CBS search")
    if method in ("relay", *DOOR_PLANNERS):
        from scripts.relay_plan import ARRIVAL
        return dict(world_paths=world_paths, robot_names=robot_names, use_sim_time=False,
                    method=method, door_grid=raw, arrival_tolerance=ARRIVAL,
                    detours=data.get("detours"),
                    both_maps="both_maps" in data.get("search", {}),
                    **({"solver": "cbs", "cbs": data["search"]["cbs"]} if method=="doors_cbs" else {}),
                    **({"mapf": data["search"]["mapf"]} if method in MAPF_EXTENSIONS else {}))
    tolerance = arrival_tolerance_m(cell_size)
    phases, _ = physical_phases(world_paths, 2 * radius + 2 * tolerance)
    return {
        "world_paths": world_paths, "robot_names": robot_names, "use_sim_time": False,
        "arrival_tolerance": tolerance, "phases": phases, "method": method,
    }


def passing_settings(args):
    robots = None
    if args.real_plan:
        robots = dict(zip(KEYS, real_robot_names(args.robots_file), strict=True))
    routes = read_plan(args.real_plan or args.schedule, args.map, case_file=args.case,
                       robots=robots, swap_file=args.swap)
    if args.passing == "rolling":
        routes = later_stop_lines(routes, footprint_radius())
    settings = dict(
        world_paths={k: entry + out[1:] for k, (entry, out) in routes.items()},
        robot_names=robots or NAMES, use_sim_time=not bool(args.real_plan), arrival_tolerance=ARRIVE_M,
    )
    return settings, routes


def confirm_stop(node, monitor=False):
    """An old zero velocity, including the one before departure, is not a stop."""
    after = time.monotonic()
    stamps = {k: node.odometry[k][2] for k in KEYS}
    first = {}

    def stopped():
        if not node.fresh_odometry():
            first.clear()
            return False
        for k in KEYS:
            received, speed, stamp, turn, _ = node.odometry[k]
            if received <= after or stamp <= stamps[k] or speed > 0.02 or turn > 0.05:
                first.pop(k, None)
            else:
                first.setdefault(k, stamp)
        return all(k in first and node.odometry[k][2] - first[k] >= 150_000_000 for k in KEYS)

    node.wait(stopped, 3, "fresh odometry showing stationary wheels", monitor=monitor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--schedule", type=Path, default=Path("results/schedule.json"))
    parser.add_argument("--delay-b-step", type=int)
    parser.add_argument("--delay-seconds", type=float, default=3.0)
    parser.add_argument("--real-plan", type=Path, help="reviewed plan from make plan-real")
    parser.add_argument("--robots-file", type=Path, help="two approved physical robot names")
    parser.add_argument("--trial", type=Path, help="new directory for telemetry and outcome")
    parser.add_argument("--observe-sim", action="store_true", help="also log Gazebo model states")
    parser.add_argument("--simulate-fault", choices=FAULTS, help="corrupt SIM supervisor input only")
    parser.add_argument("--fault-at", type=float, help="isolated SIM only, seconds from first dispatch")
    parser.add_argument("--confirm-release", action="store_true", help="wait for post-clearance feedback in SIM")
    parser.add_argument("--fine-stop", action="store_true", help="allow one bounded SIM CBS correction")
    parser.add_argument("--test-short", action="store_true", help="observed SIM CBS: short first stop for A")
    parser.add_argument("--passing", choices=("adaptive", "barrier", "rolling"))
    parser.add_argument("--coordination", choices=("relay", "relay_sync", "relay_map", "relay_map_sync"),
                        help="SIM only. Check CBS legs or replan the same endpoints on the metric map")
    parser.add_argument("--hold-b", type=float, default=0., help="SIM only, delay B's departure")
    parser.add_argument("--swap", type=Path, help="approved S1/S2 coordinates for the physical exchange")
    args = parser.parse_args()
    if bool(args.real_plan) != bool(args.robots_file):
        parser.error("Use --real-plan and --robots-file together")
    if args.real_plan and args.delay_b_step is not None:
        parser.error("The delay option is for the Gazebo experiment")
    if args.real_plan and args.observe_sim:
        parser.error("--observe-sim is for Gazebo only")
    if args.simulate_fault and (not args.observe_sim or args.real_plan
            or os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("USE_SIM_TIME") != "true"):
        parser.error("Fault injection requires isolated observed SIM")
    if args.fault_at is not None and (not args.simulate_fault or not 0 <= args.fault_at <= 300):
        parser.error("--fault-at needs an isolated SIM fault and a time in 0..300 seconds")
    if args.confirm_release and (not args.passing or args.real_plan):
        parser.error("--confirm-release requires SIM passing. REAL passing already requires confirmation")
    if args.real_plan and args.passing == "rolling":
        parser.error("Rolling preemption is for isolated Gazebo trials only")
    if (args.fine_stop or args.test_short) and (args.real_plan or args.passing or args.simulate_fault
            or os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("USE_SIM_TIME") != "true"):
        parser.error("Endpoint correction experiments require isolated SIM CBS")
    if args.test_short and (not args.observe_sim or args.delay_b_step):
        parser.error("The short-stop test requires OBSERVE=1 and no delay")
    if not math.isfinite(args.hold_b) or not 0 <= args.hold_b <= 60:
        parser.error("Use a SIM start delay of 0 to 60 seconds")
    if args.hold_b and (not args.passing or args.real_plan):
        parser.error("--hold-b is for SIM passing only")
    if (args.passing and args.delay_b_step) or (args.real_plan and not args.swap):
        parser.error("Use --swap for REAL. Step delays are for SIM CBS.")
    if args.coordination and (args.passing or args.real_plan or args.fine_stop or args.test_short):
        parser.error("Use SIM CBS only. REAL coordination is bound to the reviewed schedule.")
    if args.passing or args.real_plan or args.coordination:
        expected = ("false", "0") if args.real_plan else ("true", "1")
        if (os.environ.get("USE_SIM_TIME"), os.environ.get("ROS_LOCALHOST_ONLY")) != expected:
            parser.error("Wrong ROS clock or localhost mode for this plan")

    try:
        reference, map_hash = map_data(args.map)
        if args.passing:
            settings, routes = passing_settings(args)
        else:
            settings = physical_settings(args) if args.real_plan else simulation_settings(args)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))

    mode = "REAL" if args.real_plan else "SIM"
    strategy = args.passing or args.coordination or ("cbs_fine" if args.fine_stop else "cbs")
    door_grid = None
    detours = None
    if args.real_plan and not args.passing:
        strategy = settings.pop("method")
        door_grid = settings.pop("door_grid", None)
        detours = settings.pop("detours", None)
    details = dict(delay_b_step=args.delay_b_step,
                   delay_s=args.delay_seconds if args.delay_b_step else args.hold_b,
                   map_sha256=map_hash, fault=args.simulate_fault, observe_sim=args.observe_sim,
                   domain=os.environ.get("ROS_DOMAIN_ID"))
    if "both_maps" in settings:
        details["both_maps"] = settings.pop("both_maps")
    for key in ("mapf", "solver", "cbs"):
        if key in settings:
            details[key] = settings.pop(key)
    if detours is not None:
        details["detour"]=True
    if mode == "SIM":
        details["compact"] = os.getenv("LAB8_ARENA_SIM") == "1"
    elif os.environ.get("FIELD_SESSION"):
        details["session"] = os.environ["FIELD_SESSION"]
    if args.simulate_fault:
        details["fault_at_s"] = 3. if args.fault_at is None else args.fault_at
    if args.passing:
        details["confirm_release"] = bool(args.real_plan or args.confirm_release)
    if args.test_short:
        first = settings["world_paths"]["A"]
        if len(first) < 2 or math.dist(first[0], first[1]) < .30:
            parser.error("A must move at least 0.30 m on step one")
        details["fault"] = "short_stop"
    details["fine_stop"] = args.fine_stop
    use_relay = strategy.startswith("relay") or strategy in DOOR_PLANNERS
    # Both robots must finish a reservation interval before either advances.
    # This also keeps the waiting robot stationary for each parking leg.
    barrier = strategy.endswith("_sync") or strategy in MAPF_EXTENSIONS
    if use_relay:
        from scripts.relay_control import RelayControl
        if not args.real_plan:
            settings["arrival_tolerance"] = .03
        minimum = planned_gap(footprint_radius(), settings["arrival_tolerance"],
                              not args.real_plan and not strategy.startswith("relay_map"))
        try:
            relay, details["relay"] = compile_relay(
                settings["world_paths"], minimum, barrier=barrier,
                split_step=args.delay_b_step)
        except ValueError as error:
            parser.error(str(error))
    if args.passing:
        from scripts.passing_control import PassingControl
        from scripts.passing import Gate, swept_gap

        details.update(bays={k: routes[k][0][-1] for k in KEYS},
                       cuts={k: Gate.build(routes, k, footprint_radius()).before[-1] for k in KEYS},
                       swept_m=swept_gap(routes))
    directory = args.trial or Path("results/runs") / f"{mode}_{strategy}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    try:
        trial = Trial(directory, mode=mode, strategy=strategy, robots=settings.get("robot_names", NAMES),
                      paths=settings["world_paths"], minimum_m=2 * footprint_radius(), details=details)
    except OSError as error:
        parser.error(str(error))
    print(f"Recording {mode} {strategy} to {directory}", flush=True)

    def drive(node):
        if use_relay:
            if door_grid is not None:
                from scripts.door_lanes import Walls
                node.door_walls = Walls(door_grid, trial.info["minimum_m"] / 2)
            RelayControl(node, relay, barrier=barrier, detours=detours).run()
        elif args.passing:
            PassingControl(node, routes, strategy, args.hold_b).run()
        else:
            node.run()

    return run_trial(settings, trial, reference, drive,
                     fine_map=args.map if args.fine_stop else None, test_short=args.test_short,
                     fault=args.simulate_fault, observer="/lab8_observer/model_states" if args.observe_sim else None)


def run_trial(settings, trial, reference, drive, *, fine_map=None, test_short=False,
              fault=None, observer=None):
    """Same controller setup, checks, cancellation and stop evidence for every runner."""
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = ScheduleExecution(**settings)
    node.trial = trial
    result = 0
    reason = ""
    try:
        node.feedback = SwapFeedback(node, reference)
        if fine_map:
            node.fine_grid, _ = cleared_map(fine_map)
        node.test_short = test_short
        if fault:
            node.fault = SimFault(node, fault)
        if observer:
            node.observe_simulation(observer)
            node.wait(lambda: node.ground_truth is not None, 15, "Gazebo evaluation stream")
        drive(node)
    except (Exception, KeyboardInterrupt) as error:
        reason = str(error) or "Schedule interrupted"
        node.get_logger().error(reason)
        result = 1
    finally:
        end_ns = node.finish_ns or node.clock_ns()
        if result and trial.start_ns is not None:
            node.event("pair", "abort", reason)
        if not node.cancel_goals():
            reason = f"{reason} | cancellation unconfirmed"
            result = 1
        if result and trial.start_ns is not None:
            try:
                confirm_stop(node)
                node.event("pair", "stop_observed", "new wheel velocities only")
                node.get_logger().info("Odometry indicates both robots stopped")
            except RuntimeError:
                node.get_logger().error("STOP UNCONFIRMED: use the supervised physical stop procedure")
                reason += " | stop unconfirmed"
                node.event("pair", "stop_unconfirmed", "use supervised stop")
            trial.info["abort_at_s"] = trial.seconds(end_ns)
            end_ns = node.clock_ns()
        trial.end_ns = end_ns
        if not node.restore_controllers():
            reason = reason or "Controller tolerance restoration failed"
            result = 1
        if not trial.finish(end_ns, result == 0, reason):
            result = 1
            node.get_logger().error(f"Trial failed: {trial.info['reason']}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
