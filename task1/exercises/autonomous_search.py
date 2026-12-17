"""Your known-location ArUco mission for Lab 7."""

import math
import os
import time

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.time import Time
from tf2_ros import TransformException

from mission.node import MapPose, MissionNode


class AutonomousSearch(MissionNode):
    # The course's offline action harness supplies handles without a ROS node.
    field = None

    def __init__(self):
        super().__init__()
        from mission.field_check import FieldCheck
        self.field = FieldCheck(self)
        if not self.get_parameter("use_sim_time").value or os.getenv("LAB7_ARENA_SIM") == "1":
            self.field.watch_resets()
        # Have the response channel ready before the first navigation request.
        from action_msgs.srv import CancelGoal
        self.cancel_client = self.create_client(CancelGoal, "/navigate_to_pose/_action/cancel_goal")

    def cancel(self, handle):
        try:
            cancellation = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancellation, timeout_sec=1.0)
            confirmed = (cancellation.done() and cancellation.result().return_code == 0
                         and cancellation.result().goals_canceling)
        except Exception:
            confirmed = False
        if not confirmed:
            self.get_logger().error("Cancellation unconfirmed. Use the supervised stop procedure")
        if self.field is not None:
            self.field.data["cancel_acknowledged"] = bool(confirmed)
            self.observe_stop()

    def observe_stop(self):
        """Report new wheel feedback separately from Nav2 and cancellation status."""
        try:
            stopped = self.field.observe_stop()
        except Exception as error:
            self.get_logger().error(f"Unable to check wheel feedback: {error}")
            stopped = False
        self.field.data["stop_observed"] = stopped
        if not stopped:
            self.get_logger().error("STOP UNCONFIRMED: use the supervised stop procedure")
        else:
            self.get_logger().warning("New odometry shows low wheel speed. Verify a physical stop.")

    def cancel_unanswered(self, goal_id):
        """A missing handle does not mean Nav2 never accepted our request."""
        from action_msgs.srv import CancelGoal
        confirmed = False
        try:
            # Zero ID + zero stamp means cancel ALL goals. Never send that.
            if goal_id is None or not any(goal_id.uuid):
                raise ValueError("No unique request ID")
            request = CancelGoal.Request()
            request.goal_info.goal_id = goal_id  # zero timestamp scopes this to the exact ID
            if not self.cancel_client.wait_for_service(timeout_sec=.5):
                raise RuntimeError("Nav2 cancel service unavailable")
            future = self.cancel_client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=1.)
            if future.done():
                reply = future.result()
                confirmed = reply.return_code == 0 and any(
                    info.goal_id == goal_id for info in reply.goals_canceling)
        except Exception as error:
            self.get_logger().error(f"Cannot confirm cancellation by ID: {error}")
        self.field.data["cancel_acknowledged"] = confirmed
        if not confirmed:
            self.get_logger().error("Goal state unknown. Use the supervised stop procedure")
        # Keep goal_reply unknown even with a low wheel reading. A late
        # request may still arrive and the site supervisor must verify it.
        self.observe_stop()

    def recover_late_reply(self, sent, goal_id=None):
        """Never repeat a navigation request. Use its handle or exact UUID."""
        if self.field is None:
            return
        self.field.data["goal_reply"] = "unknown"
        self.get_logger().error("Goal acknowledgement missing. Use the supervised stop procedure now.")
        try:
            if not sent.done():
                rclpy.spin_until_future_complete(self, sent, timeout_sec=1.)
            if sent.done():
                handle = sent.result()
                if handle.accepted:
                    self.field.data["goal_reply"] = "accepted_late"
                    self.cancel(handle)
                else:
                    self.field.data["goal_reply"] = "rejected_late"
                return
        except Exception as error:
            self.get_logger().error(f"Goal state unknown: {error}")
        if goal_id is not None:
            self.cancel_unanswered(goal_id)

    def navigate_to(self, pose: MapPose) -> None:
        """Send a goal and return only after verifying arrival.

        ``pose`` gives the map x, y and heading in metres and radians. Use
        ``self.action`` and the ROS clock. Bound the action wait by
        ``self.goal_timeout_s`` and request cancellation if an accepted goal
        times out. Raise RuntimeError on failure or TimeoutError on a timeout.

        After action success, use ``self.tf_buffer`` to verify the pose in
        ``map`` for ``self.base_frame``. Allow up to ``self.arrival_timeout_s``
        for TF to settle. Compare both position and wrapped heading against
        the supplied tolerances and raise RuntimeError if arrival cannot be verified.
        """
        deadline = time.monotonic() + self.goal_timeout_s
        if not self.action.wait_for_server(timeout_sec=min(5., self.goal_timeout_s)):
            raise TimeoutError("Nav2 action server did not become ready")
        if self.field is not None:
            self.field.check()
            if not self.field.stopped():
                raise RuntimeError("Expected stationary wheels before sending a goal")

        x, y, heading = pose
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(heading / 2.0)
        goal.pose.pose.orientation.w = math.cos(heading / 2.0)

        from unique_identifier_msgs.msg import UUID
        from uuid import uuid4
        goal_id = UUID(uuid=list(uuid4().bytes))
        sent = self.action.send_goal_async(goal, goal_uuid=goal_id)
        try:
            rclpy.spin_until_future_complete(
                self, sent, timeout_sec=min(4., max(0.0, deadline - time.monotonic()))
            )
            if not sent.done():
                raise TimeoutError("Goal acceptance timed out. Use the supervised stop procedure")
            handle = sent.result()
        except (Exception, KeyboardInterrupt):
            self.recover_late_reply(sent, goal_id)
            raise
        if self.field is not None:
            self.field.data["goal_reply"] = "accepted" if handle.accepted else "rejected"
        if not handle.accepted:
            raise RuntimeError("Nav2 rejected the goal")

        try:
            completed = handle.get_result_async()
            checkpoint = None
            while rclpy.ok() and not completed.done() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=max(0., min(.05, deadline-time.monotonic())))
                if self.field is not None:
                    at = self.field.check()
                    # A real turn counts as Nav2 progress, but rocking back
                    # and forth in a doorway must not reset the timer forever.
                    if os.getenv("FIELD_SESSION") or os.getenv("LAB7_ARENA_SIM") == "1":
                        now = self.get_clock().now().nanoseconds
                        if checkpoint is None or math.dist(checkpoint[1],at[:2]) >= .05:
                            checkpoint = (now,at[:2])
                        elif now-checkpoint[0] > 18_000_000_000 and not completed.done():
                            raise RuntimeError("18 秒内位置变化不足 5 cm。检查门边是否受阻或反复转向")
            if not completed.done():
                raise TimeoutError("Nav2 timeout or shutdown. Cancellation was requested")
            status = completed.result().status
        except (Exception, KeyboardInterrupt):
            self.cancel(handle)
            raise
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError("Nav2 did not succeed at the goal")

        arrival_deadline = time.monotonic() + self.arrival_timeout_s
        while rclpy.ok():
            try:
                measured = self.tf_buffer.lookup_transform("map", self.base_frame, Time())
            except TransformException:
                pass
            else:
                position = measured.transform.translation
                rotation = measured.transform.rotation
                measured_heading = math.atan2(
                    2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
                    1.0 - 2.0 * (rotation.y ** 2 + rotation.z ** 2),
                )
                distance = math.hypot(position.x - x, position.y - y)
                heading_error = abs(math.remainder(measured_heading - heading, math.tau))
                if self.field is not None:
                    self.field.check()
                if (distance <= self.position_tolerance_m
                        and heading_error <= self.heading_tolerance_rad
                        and (self.field is None or self.field.stopped())):
                    if self.field is not None:
                        self.field.arrived(pose, [position.x, position.y, measured_heading])
                    self.get_logger().info(
                        f"Verified map pose [{position.x:.3f}, {position.y:.3f}, "
                        f"{measured_heading:.3f}]"
                    )
                    return

            remaining = arrival_deadline - time.monotonic()
            if remaining <= 0.0:
                break
            rclpy.spin_once(self, timeout_sec=min(0.1, remaining))

        raise RuntimeError("Could not verify arrival position and heading in map TF")

    def run_mission(self) -> str:
        """Read each room's sign in ``self.visit_order``, then park.

        Use ``self.view_poses`` and ``self.goal_poses``, both keyed by room.
        After each verified view stop, call ``self.marker_reader.read_marker()``
        for the ID, label and source timestamp. Raise RuntimeError on an
        unreadable sign or if the three readings fail to identify exactly one
        room with ``self.target_fruit``.

        Return the selected room key after verified arrival at its parking goal.
        """
        chosen, reason = None, "interrupted"
        try:
            if self.field is not None:
                self.field.start()
                if os.environ.get("FIELD_REVIEW") and self.field.data.get("mode") == "REAL":
                    from check_mission_config import before_dispatch
                    before_dispatch(self)
                elif os.getenv("LAB7_SCOUT") in ("1","123") or os.getenv("LAB7_ARENA_SIM") == "1":
                    from check_mission_config import sim_scout
                    sim_scout(self)
            chosen = self.search()
            reason = ""
            return chosen
        except Exception as error:
            reason = str(error) or type(error).__name__
            raise
        finally:
            if self.field is not None:
                if (chosen is None and self.field.data.get("goal_reply") == "accepted"
                        and "stop_observed" not in self.field.data):
                    # An aborted action or a failed camera read is no proof of standstill.
                    self.observe_stop()
                self.field.finish(chosen, reason)

    def search(self):
        matches, evidence = [], []
        for room in self.visit_order:
            self.navigate_to(self.view_poses[room])
            if self.field is not None:
                if os.getenv("LAB7_ARENA_SIM") == "1" and self.field.data.get("mode") == "SIM":
                    self.field.await_still(fresh=True)
                    self.field.check(self.view_poses[room])
                self.marker_reader.monitor = lambda room=room: self.field.check(self.view_poses[room])
            try:
                reading = self.marker_reader.read_marker()
            finally:
                if self.field is not None:
                    self.marker_reader.monitor = None
            if reading is None:
                raise RuntimeError(f"Could not read a fresh sign at {room}")

            marker_id, fruit, stamp_ns = reading
            if self.field is not None:
                self.field.sign(room, marker_id, fruit, self.marker_reader.stamps)
            evidence.append((marker_id, stamp_ns))
            self.get_logger().info(
                f"{room} read ID {marker_id} ({fruit}) at image time {stamp_ns} ns"
            )
            if fruit == self.target_fruit:
                matches.append(room)

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one room with {self.target_fruit}, found {len(matches)}"
            )
        if len({marker for marker, _ in evidence}) != len(evidence):
            raise RuntimeError("A sign ID repeated across rooms. Check the viewing poses")
        if any(a[1] >= b[1] for a, b in zip(evidence, evidence[1:])):
            raise RuntimeError("Non-advancing camera times across rooms")

        chosen = matches[0]
        self.navigate_to(self.goal_poses[chosen])
        return chosen
