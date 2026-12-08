"""Optional world-frame force applied at the drone's center of mass."""

from dataclasses import dataclass

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class ForcePulse:
    start: float
    duration: float
    newtons: tuple[float, float, float]

    def __post_init__(self):
        if (
            np.shape(self.newtons) != (3,)
            or not np.isfinite(self.newtons).all()
            or not np.isfinite([self.start, self.duration]).all()
            or self.start < 0
            or self.duration <= 0
        ):
            raise ValueError("force requires finite (start >= 0, duration > 0, Fx, Fy, Fz)")

    def apply(self, sim, time_s):
        if self.start <= time_s < self.start + self.duration:
            client, drone = sim.getPyBulletClient(), int(sim.getDroneIds()[0])
            position, _ = p.getBasePositionAndOrientation(drone, physicsClientId=client)
            p.applyExternalForce(
                drone, -1, self.newtons, position, p.WORLD_FRAME, physicsClientId=client
            )
