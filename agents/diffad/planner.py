"""Look up a local navigation command on the evaluator's downsampled GPS plan."""
import math

import numpy as np
from scipy.optimize import newton


RADIUS = 6378137.0


def _mercator_y(latitude):
    return math.log(math.tan(math.radians(90 + latitude) / 2))


class RoutePlanner:
    def __init__(self, gps_plan, world_start):
        fix = gps_plan[0][0]
        northing = _mercator_y(fix["lat"])

        def origin_error(latitude):
            return RADIUS * math.cos(math.radians(latitude)) * (northing - _mercator_y(latitude)) + world_start.y

        self.latitude = newton(origin_error, 0.0)
        self.scale = RADIUS * math.cos(math.radians(self.latitude))
        # Preserve the evaluated agent's route-anchored longitude convention.
        self.longitude = fix["lon"] - math.degrees(world_start.x * self.latitude / self.scale)
        self.origin_y = _mercator_y(self.latitude)
        self.points = np.stack([self.position((gps["lat"], gps["lon"])) for gps, _ in gps_plan])
        self.commands = [command for _, command in gps_plan]
        segments = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.distance = np.concatenate(([0.0], np.cumsum(segments)))
        self.start = 0

    def position(self, lat_lon):
        lat, lon = lat_lon
        return self.scale * np.array([math.radians(lon - self.longitude), self.origin_y - _mercator_y(lat)])

    def next_waypoint(self, position):
        if len(self.points) == 1:
            return self.points[0], self.commands[0]
        # Include the segment crossing the 50 m lookahead. Advance the route
        # past the farthest reachable node within a four-meter radius.
        end = min(len(self.points), np.searchsorted(self.distance, self.distance[self.start] + 50.0,
                                                   side="right") + 1)
        indices = np.arange(self.start + 1, end)
        distances = np.linalg.norm(self.points[indices] - position, axis=1)
        reachable = np.flatnonzero(distances <= 4.0)
        if reachable.size:
            furthest = reachable[np.argmax(distances[reachable])]
            self.start = min(indices[furthest], len(self.points) - 2)
        index = self.start + 1
        return self.points[index], self.commands[index]
