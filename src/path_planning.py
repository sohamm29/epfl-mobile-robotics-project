from heapq import heappop, heappush
from time import perf_counter

import cv2
import numpy as np
from loguru import logger

from src.config import CONFIG, PathPlanningConfig
from src.data_types import Map, Path, Point, State
from src.utils import angle_diff, cell_to_cm, cm_to_cell
from src.visualizer import grid_to_image, to_px


class PathPlanner:
    def __init__(self, cfg: PathPlanningConfig = CONFIG.path_planning):
        """
        Function called on class instantiation, i.e. with planner = PathPlanner().
        Handles A* configuration and path computation over a generated Grid.
        """
        self._cfg = cfg

    def display(
        self,
        map: Map,
        path: Path | None,
        explored: set[Point] | None = None,
        base: np.ndarray | None = None,
        px_per_cell: int | None = None,
    ) -> np.ndarray | None:
        """
        Return a BGR image of the path (green) on top of the occupancy grid.
        - explored: optional set of explored cells (row, col), drawn in light green.
        - base: optional image to draw on, e.g. MapHandler.display() (must be drawn with the same px_per_cell).
        Returns None if the map has no grid.
        """
        if map.grid is None:
            return None

        if px_per_cell is None:
            px_per_cell = self._cfg.display_px_per_cell

        vis_cfg = CONFIG.visualizer
        image = base.copy() if base is not None else grid_to_image(map.grid, px_per_cell, self._cfg.obstacle_weight)

        for row, col in explored or ():
            if map.grid[int(row), int(col)] > 0:
                continue  # keep obstacles and dilation visible
            x, y = to_px(row, col, px_per_cell)
            cv2.rectangle(image, (x, y), (x + px_per_cell - 1, y + px_per_cell - 1), vis_cfg.explored_color, -1)

        if path is not None and path.waypoints:
            # waypoints are in the control frame (x, y) cm -> convert to continuous padded cells
            res = map.cell_resolution
            pts = np.array([to_px(*cm_to_cell(wp, res), px_per_cell) for wp in path.waypoints], dtype=np.int32)
            cv2.polylines(image, [pts], isClosed=False, color=vis_cfg.path_color, thickness=2)
            for p in pts:
                cv2.circle(image, (int(p[0]), int(p[1])), 3, vis_cfg.path_color, -1)
        return image

    def _heuristic(self, a: State, b: State) -> float:
        """
        Simple heuristic for A* path planning algorithm, determining Octile distance to the goal

        Args:
         - a (State): Current state in grid
         - b (State): Goal state in grid
        """
        dx = abs(a.position[0] - b.position[0])
        dy = abs(a.position[1] - b.position[1])
        if a.heading is not None and b.heading is not None:
            turning_cost = self._cfg.turning_weight * abs(angle_diff(a.heading, b.heading))
        else:
            turning_cost = 0.0
        return float((dx + dy) + (np.sqrt(2) - 2) * min(dx, dy) + turning_cost)

    def plan(
        self,
        map: Map,
        prune: bool | None = None,
        max_prune_dist: int | None = None,
        max_prune_cost: float | None = None,
    ) -> tuple[Path | None, set[Point], int]:
        """
        Run the A* search algorithm on the input Grid,
        start -> goal and return a Path object.
        If prune is True it will post-process optimize the path.
        """
        if prune is None:
            prune = self._cfg.prune
        if max_prune_dist is None:
            max_prune_dist = self._cfg.max_prune_dist
        if max_prune_cost is None:
            max_prune_cost = self._cfg.max_prune_cost
        start_cell = (int(round(map.start_state.position[0])), int(round(map.start_state.position[1])))
        goal_cell = (int(round(map.goal_state.position[0])), int(round(map.goal_state.position[1])))
        S: State = State(position=start_cell, heading=map.start_state.heading)
        G: State = State(position=goal_cell, heading=map.goal_state.heading)
        came_from: dict[State, State] = {}
        g_costs: dict[Point, float] = {S.position: 0.0}
        explored: set[Point] = set()
        operation_count = 0

        open_set = [(self._heuristic(S, G), 0.0, operation_count, S)]
        current_state: State = S

        if map.grid is None:
            logger.info("Grid object within Map is None.")
            return None, explored, operation_count

        while open_set:
            current_f_cost, current_g_cost, _, current_state = heappop(open_set)
            explored.add(current_state.position)

            if current_state.position == G.position:
                break

            r, c = int(current_state.position[0]), int(current_state.position[1])
            neighbours = [  # Scan all surrounding positions, including diagonally
                # (0 deg = North/Up, 90 deg = East/Right)
                State(position=(r + 1, c), heading=180),  # Down (South)
                State(position=(r - 1, c), heading=0),  # Up (North)
                State(position=(r, c + 1), heading=90),  # Right (East)
                State(position=(r, c - 1), heading=-90),  # Left (West)
                State(position=(r + 1, c + 1), heading=135),  # Down-Right (South-East)
                State(position=(r - 1, c + 1), heading=45),  # Up-Right (North-East)
                State(position=(r + 1, c - 1), heading=-135),  # Down-Left (South-West)
                State(position=(r - 1, c - 1), heading=-45),  # Up-Left (North-West)
            ]

            for neighbour in neighbours:
                nr, nc = int(neighbour.position[0]), int(neighbour.position[1])
                # Check the position is within bounds
                if 0 <= nr < map.dimensions[0] and 0 <= nc < map.dimensions[1]:
                    # Check the position is not an obstacle
                    if map.grid[nr][nc] != self._cfg.obstacle_weight:
                        if neighbour.heading is not None and current_state.heading is not None:
                            turning_cost = self._cfg.turning_weight * abs(angle_diff(neighbour.heading, current_state.heading))
                        else:
                            turning_cost = 0.0
                        tentative_g_cost = float(current_g_cost + self._cfg.movement_weight + map.grid[nr, nc] + turning_cost)

                        if neighbour.position not in g_costs or g_costs[neighbour.position] > tentative_g_cost:
                            g_costs[neighbour.position] = tentative_g_cost
                            came_from[neighbour] = current_state

                            operation_count += 1

                            f_cost = tentative_g_cost + self._heuristic(neighbour, G)
                            heappush(open_set, (f_cost, tentative_g_cost, operation_count, neighbour))

        if current_state.position == G.position:
            solution: list[Point] = []
            while current_state.position != S.position:
                solution.append(current_state.position)
                current_state = came_from[current_state]
            solution.append(S.position)
            solution.reverse()

            ideal_path = Path(waypoints=solution, cost=g_costs[G.position])

            # Both branches return waypoints in the control frame, (x, y) cm
            if prune:
                ideal_path = self._line_of_sight_pruning(map, ideal_path, max_prune_dist, max_prune_cost)
            else:
                ideal_path = self._convert_path_from_cells_to_points(ideal_path, map)

            logger.info(f"Path={ideal_path}")
            return ideal_path, explored, operation_count
        else:
            logger.info("Path planning could not find a solution.")
            return None, explored, operation_count

    def _bresenham_line(self, from_pos: Point, to_point: Point) -> Path:
        """
        Given two Point coordinates, use the Bresenham algorithm to
        determine the straight-line Path from one to another

        Args:
         - a: starting coordinate
         - b: ending coordinate
        """
        line: list[Point] = []
        dx = abs(from_pos[0] - to_point[0])
        sx = 1 if (from_pos[0] < to_point[0]) else -1
        dy = -abs(from_pos[1] - to_point[1])
        sy = 1 if (from_pos[1] < to_point[1]) else -1
        error = dx + dy

        x, y = from_pos[0], from_pos[1]
        while True:
            line.append((x, y))
            e2 = 2 * error
            if e2 >= dy:
                if x == to_point[0]:
                    break
                error += dy
                x += sx
            if e2 <= dx:
                if y == to_point[1]:
                    break
                error += dx
                y += sy

        return Path(waypoints=line)

    def _line_of_sight_pruning(self, map: Map, path: Path, max_prune_dist: int, max_prune_cost: float) -> Path:
        """
        Line-of-sight pruning determines what points in the Path can be skipped entirlely for a smaller Path -
        for each point we see what the farthest point that we can see without any obstacles is,
        and skip any points in between.

        max_prune_dist: looks "n" waypoints into the future.
        max_prune_cost: minimum defined threshold to evaluate terrain as candidate
        """
        pruned_points: list[Point] = [path.waypoints[0]]

        i = 0
        start_time = perf_counter()
        while i < len(path.waypoints) - 1:
            waypoint = path.waypoints[i]

            best_j = i + 2 + max_prune_dist
            for j in range(i + 2, min(len(path.waypoints), i + 3 + max_prune_dist)):
                line = self._bresenham_line(waypoint, path.waypoints[j])
                collision = False
                for p in line.waypoints:
                    if map.grid is not None and map.grid[p[0]][p[1]] > max_prune_cost:
                        collision = True
                        break

                if collision:
                    best_j = j - 1
                    break
                elif j == len(path.waypoints) - 1:
                    best_j = len(path.waypoints) - 1
                    break

            # Snap best_j to the maximum value as a precaution
            best_j = best_j if best_j <= (len(path.waypoints) - 1) else (len(path.waypoints) - 1)

            pruned_points.append(path.waypoints[best_j])
            i = best_j

        end_time = perf_counter()
        pruned_path = Path(waypoints=pruned_points, cost=path.cost)
        logger.info(f"Original Path Size = {len(path.waypoints)} Pruned Path Size = {len(pruned_path.waypoints)}")
        logger.info(f"Pruning Duration = {(end_time - start_time):.4f}s")
        logger.debug(f"Prunned Path= {pruned_path}")
        return self._convert_path_from_cells_to_points(pruned_path, map)

    def _convert_path_from_cells_to_points(self, path: Path, grid_map: Map) -> Path:
        """
        Path is currently operated as padded grid cells (row, col); converts it to control frame (x, y) cm (cell centres).
        """
        path.waypoints = [cell_to_cm(cell, grid_map.cell_resolution) for cell in path.waypoints]
        return path
