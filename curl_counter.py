"""Right arm repetitions with hysteresis and two-frame endpoint confirmation."""


class CurlCounter:
    def __init__(self):
        self.count = 0
        self._restart()

    def _restart(self):
        self.phase = "Extend arm"
        self.frames = 0

    def update(self, angle):
        if angle is None or not 0 <= angle <= 180:
            self._restart()
            return
        reached = angle <= 50 if self.phase == "Curl up" else angle >= 140
        self.frames = self.frames + 1 if reached else 0
        if self.frames < 2:
            return
        self.frames = 0
        if self.phase == "Curl up":
            self.phase = "Lower arm"
        else:
            if self.phase == "Lower arm":
                self.count += 1
            self.phase = "Curl up"
