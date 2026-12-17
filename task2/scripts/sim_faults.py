"""Two different experiments. Neither changes the real robot or its radio.

SimFault only alters the evaluator's copy of messages. The separate traction
test changes contact physics in a temporary Gazebo model for the second robot.
"""

import math
import os

FAULTS = ("wifi", "blackout", "slip", "laser", "blink")


def traction_test(model, name):
    """Apply a benchmark-only contact change to B's temporary model in memory."""
    value = os.environ.get("LAB8_WHEEL_MU")
    if not value or name != "tb_lab8_b":
        return
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("USE_SIM_TIME") != "true":
        raise ValueError("The wheel traction experiment requires isolated simulation")
    mu = float(value)
    if not 0.001 <= mu <= 1.0:
        raise ValueError("ODE traction coefficient outside test range")
    for side in ("left", "right"):
        wheel = f"model/link[@name='wheel_{side}_link']/collision/surface/friction/ode"
        for key in ("mu", "mu2"):
            field = model.find(f"{wheel}/{key}")
            if field is None:
                raise ValueError(f"Missing {side} wheel friction field {key}")
            field.text = str(mu)
    print(f"Benchmark {name} wheel mu and mu2 = {mu}", flush=True)


class SimFault:
    def __init__(self, node, name):
        if (not node.using_sim_time or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
                or node.trial.info["mode"] != "SIM" or name not in FAULTS):
            raise ValueError("Sensor faults are only for isolated, observed SIM trials")
        self.node, self.name = node, name
        self.started = self.restored = False
        self.offset = None
        self.at_s = node.trial.info.get("details", {}).get("fault_at_s", 3.)

    def elapsed(self, key):
        trial = self.node.trial
        if key != "B" or trial.start_ns is None or trial.end_ns is not None:
            return -1.
        t = trial.seconds(self.node.clock_ns()) - self.at_s
        if t >= 0 and not self.started:
            self.started = True
            self.node.event("pair", "inject", f"B {self.name} (supervisor input only)")
        return t

    def restore(self):
        if not self.restored:
            self.node.event("pair", "restored", f"B {self.name}")
            self.restored = True

    def odometry(self, key, msg):
        t = self.elapsed(key)
        if t < 0:
            return True
        if self.name in ("wifi", "blackout"):
            if t < 1.2 or self.name == "blackout":
                return False
            self.restore()
        elif self.name == "slip":
            if self.offset is None:
                q = msg.pose.pose.orientation
                yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
                self.offset = math.cos(yaw), math.sin(yaw)
            # A wheel estimate pulling ahead of actual progress.
            msg.pose.pose.position.x += min(1., t) * .28 * self.offset[0]
            msg.pose.pose.position.y += min(1., t) * .28 * self.offset[1]
        return True

    def score(self, key, count, score):
        t = self.elapsed(key)
        if t >= 0 and self.name in ("laser", "blink"):
            if t < (0.9 if self.name == "laser" else .24):
                return count, 0.
            self.restore()
        return count, score
