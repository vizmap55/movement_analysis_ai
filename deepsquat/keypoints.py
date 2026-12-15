from dataclasses import dataclass
from enum import IntEnum

Segment = tuple[int, int]


class Kp(IntEnum):
    NOSE = 0
    L_EYE = 1
    R_EYE = 2
    L_EAR = 3
    R_EAR = 4
    L_SHOULDER = 5
    R_SHOULDER = 6
    L_ELBOW = 7
    R_ELBOW = 8
    L_WRIST = 9
    R_WRIST = 10
    L_HIP = 11
    R_HIP = 12
    L_KNEE = 13
    R_KNEE = 14
    L_ANKLE = 15
    R_ANKLE = 16


NUM_KEYPOINTS = len(Kp)


@dataclass(frozen=True)
class Leg:
    shoulder: int
    hip: int
    knee: int
    ankle: int

    @property
    def joints(self) -> tuple[int, int, int, int]:
        return (self.shoulder, self.hip, self.knee, self.ankle)


LEGS: dict[str, Leg] = {
    "left": Leg(Kp.L_SHOULDER, Kp.L_HIP, Kp.L_KNEE, Kp.L_ANKLE),
    "right": Leg(Kp.R_SHOULDER, Kp.R_HIP, Kp.R_KNEE, Kp.R_ANKLE),
}

SKELETON: tuple[Segment, ...] = (
    (Kp.NOSE, Kp.L_EYE),
    (Kp.NOSE, Kp.R_EYE),
    (Kp.L_EYE, Kp.L_EAR),
    (Kp.R_EYE, Kp.R_EAR),
    (Kp.L_SHOULDER, Kp.R_SHOULDER),
    (Kp.L_SHOULDER, Kp.L_ELBOW),
    (Kp.L_ELBOW, Kp.L_WRIST),
    (Kp.R_SHOULDER, Kp.R_ELBOW),
    (Kp.R_ELBOW, Kp.R_WRIST),
    (Kp.L_SHOULDER, Kp.L_HIP),
    (Kp.R_SHOULDER, Kp.R_HIP),
    (Kp.L_HIP, Kp.R_HIP),
    (Kp.L_HIP, Kp.L_KNEE),
    (Kp.L_KNEE, Kp.L_ANKLE),
    (Kp.R_HIP, Kp.R_KNEE),
    (Kp.R_KNEE, Kp.R_ANKLE),
)


def normalize_segment(segment: Segment) -> Segment:
    a, b = int(segment[0]), int(segment[1])
    return (a, b) if a <= b else (b, a)
