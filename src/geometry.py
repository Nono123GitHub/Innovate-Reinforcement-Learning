"""
Pure geometry utilities for DECODE environment.

This module contains stateless geometry functions used for:
- Collision detection (point-in-rect, point-in-triangle, segment intersection)
- Distance calculations (point-to-segment, segment-to-rect)
- Launch zone detection (rect-intersects-triangle)

All functions are pure (no side effects) and can be easily unit tested.
"""

from __future__ import annotations

import math
from typing import Tuple, List, Optional

# Type aliases for clarity
Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # (left, bottom, right, top)
Triangle = Tuple[Point, Point, Point]
Segment = Tuple[Point, Point]


# ============================================================
# BASIC GEOMETRY
# ============================================================

def robot_rect(x: float, y: float, side: float) -> Rect:
    """
    Compute bounding box for a robot at position (x, y).
    
    Args:
        x: Robot center x coordinate
        y: Robot center y coordinate  
        side: Robot side length (square robot)
        
    Returns:
        Tuple (left, bottom, right, top) representing the bounding box
    """
    half = side / 2.0
    return (x - half, y - half, x + half, y + half)


def robot_rect_from_robot(robot, side: float) -> Rect:
    """
    Compute bounding box for a Robot object.
    
    Args:
        robot: Robot object with x, y attributes
        side: Robot side length
        
    Returns:
        Tuple (left, bottom, right, top) representing the bounding box
    """
    return robot_rect(robot.x, robot.y, side)


def point_in_rect(p: Point, r: Rect) -> bool:
    """
    Check if a point is inside a rectangle (inclusive).
    
    Args:
        p: Point (x, y)
        r: Rectangle (left, bottom, right, top)
        
    Returns:
        True if point is inside or on boundary of rectangle
    """
    x, y = p
    left, bottom, right, top = r
    return (left <= x <= right) and (bottom <= y <= top)


def point_in_triangle(p: Point, a: Point, b: Point, c: Point) -> bool:
    """
    Check if a point is inside a triangle using the sign/orientation method.
    
    Args:
        p: Point to test
        a, b, c: Triangle vertices...
        
    Returns:
        True if point is inside or on boundary of triangle
    """
    def sign(p1: Point, p2: Point, p3: Point) -> float:
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    
    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    
    return not (has_neg and has_pos)


# ============================================================
# SEGMENT OPERATIONS
# ============================================================

def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """
    Check if two line segments intersect.
    
    Uses orientation-based algorithm with collinear point handling.
    
    Args:
        p1, p2: Endpoints of first segment
        q1, q2: Endpoints of second segment
        
    Returns:
        True if segments intersect (including touching at endpoints)
    """
    def orient(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    
    def on_seg(a: Point, b: Point, c: Point) -> bool:
        return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and 
                min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    # General case: segments straddle each other
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    
    # Special cases: collinear points
    if abs(o1) < 1e-9 and on_seg(p1, p2, q1):
        return True
    if abs(o2) < 1e-9 and on_seg(p1, p2, q2):
        return True
    if abs(o3) < 1e-9 and on_seg(q1, q2, p1):
        return True
    if abs(o4) < 1e-9 and on_seg(q1, q2, p2):
        return True
    
    return False


def point_to_segment_distance(px: float, py: float, 
                               ax: float, ay: float, 
                               bx: float, by: float) -> float:
    """
    Compute the minimum distance from a point to a line segment.
    
    Args:
        px, py: Point coordinates
        ax, ay: Segment start point
        bx, by: Segment end point
        
    Returns:
        Minimum distance from point to segment
    """
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    ab_len2 = abx * abx + aby * aby
    
    # Degenerate segment (single point)
    if ab_len2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    
    # Project point onto line, clamped to segment
    t = (apx * abx + apy * aby) / ab_len2
    t = max(0.0, min(1.0, t))
    
    # Closest point on segment
    cx, cy = ax + t * abx, ay + t * aby
    return math.hypot(px - cx, py - cy)


def segment_segment_distance(p1: Point, p2: Point, q1: Point, q2: Point) -> float:
    """
    Compute the minimum distance between two line segments.
    
    Args:
        p1, p2: Endpoints of first segment
        q1, q2: Endpoints of second segment
        
    Returns:
        Minimum distance between segments (0 if they intersect)
    """
    if segments_intersect(p1, p2, q1, q2):
        return 0.0
    
    # Check all four endpoint-to-segment distances
    d1 = point_to_segment_distance(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1])
    d2 = point_to_segment_distance(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1])
    d3 = point_to_segment_distance(q1[0], q1[1], p1[0], p1[1], p2[0], p2[1])
    d4 = point_to_segment_distance(q2[0], q2[1], p1[0], p1[1], p2[0], p2[1])
    
    return min(d1, d2, d3, d4)


# ============================================================
# RECTANGLE OPERATIONS
# ============================================================

def segment_intersects_rect(p1: Point, p2: Point, r: Rect) -> bool:
    """
    Check if a line segment intersects a rectangle.
    
    Args:
        p1, p2: Segment endpoints
        r: Rectangle (left, bottom, right, top)
        
    Returns:
        True if segment intersects rectangle (including boundary)
    """
    # Check if either endpoint is inside
    if point_in_rect(p1, r) or point_in_rect(p2, r):
        return True
    
    # Check intersection with each edge
    left, bottom, right, top = r
    edges = [
        ((left, bottom), (right, bottom)),   # Bottom edge
        ((right, bottom), (right, top)),     # Right edge
        ((right, top), (left, top)),         # Top edge
        ((left, top), (left, bottom))        # Left edge
    ]
    
    return any(segments_intersect(p1, p2, e1, e2) for (e1, e2) in edges)


def segment_distance_to_rect(p1: Point, p2: Point, r: Rect) -> float:
    """
    Compute minimum distance from a line segment to a rectangle.
    
    Args:
        p1, p2: Segment endpoints
        r: Rectangle (left, bottom, right, top)
        
    Returns:
        Minimum distance (0 if they intersect)
    """
    if segment_intersects_rect(p1, p2, r):
        return 0.0
    
    left, bottom, right, top = r
    edges = [
        ((left, bottom), (right, bottom)),
        ((right, bottom), (right, top)),
        ((right, top), (left, top)),
        ((left, top), (left, bottom))
    ]
    
    # Distance to each edge
    d = min(segment_segment_distance(p1, p2, e1, e2) for (e1, e2) in edges)
    
    # Also check distance from segment endpoints to rectangle
    def point_rect_dist(pt: Point) -> float:
        x, y = pt
        # Clamp point to rectangle
        cx = min(max(x, left), right)
        cy = min(max(y, bottom), top)
        return math.hypot(x - cx, y - cy)
    
    return min(d, point_rect_dist(p1), point_rect_dist(p2))


# ============================================================
# TRIANGLE-RECTANGLE INTERSECTION
# ============================================================

def rect_intersects_triangle(r: Rect, tri: Triangle) -> bool:
    """
    Check if a rectangle intersects a triangle.
    
    Args:
        r: Rectangle (left, bottom, right, top)
        tri: Triangle as tuple of three points ((x1,y1), (x2,y2), (x3,y3))
        
    Returns:
        True if rectangle and triangle overlap
    """
    a, b, c = tri
    left, bottom, right, top = r
    
    # Get rectangle corners
    rect_pts = [(left, bottom), (right, bottom), (right, top), (left, top)]
    
    # Check if any rectangle corner is inside triangle
    if any(point_in_triangle(p, a, b, c) for p in rect_pts):
        return True
    
    # Check if any triangle vertex is inside rectangle
    if any(point_in_rect(v, r) for v in (a, b, c)):
        return True
    
    # Check if any triangle edge intersects any rectangle edge
    tri_edges = [(a, b), (b, c), (c, a)]
    rect_edges = [
        ((left, bottom), (right, bottom)),
        ((right, bottom), (right, top)),
        ((right, top), (left, top)),
        ((left, top), (left, bottom))
    ]
    
    for e1, e2 in tri_edges:
        for f1, f2 in rect_edges:
            if segments_intersect(e1, e2, f1, f2):
                return True
    
    return False


# ============================================================
# LAUNCH ZONE DETECTION (Field-specific)
# ============================================================

def robot_overlaps_launch_line(robot_rect: Rect, 
                                launch_line_segments: List[Segment],
                                tape_half_width: float) -> bool:
    """
    Check if a robot overlaps any launch line.
    
    Args:
        robot_rect: Robot bounding box (left, bottom, right, top)
        launch_line_segments: List of (point1, point2) segments
        tape_half_width: Half width of the launch line tape
        
    Returns:
        True if robot overlaps any launch line
    """
    for (p1, p2) in launch_line_segments:
        if segment_distance_to_rect(p1, p2, robot_rect) <= tape_half_width + 1e-9:
            return True
    return False


def robot_in_launch_zone(robot_rect: Rect, 
                          launch_triangles: List[Triangle]) -> bool:
    """
    Check if a robot is inside any launch zone triangle.
    
    Args:
        robot_rect: Robot bounding box
        launch_triangles: List of triangle zones
        
    Returns:
        True if robot intersects any launch zone
    """
    for tri in launch_triangles:
        if rect_intersects_triangle(robot_rect, tri):
            return True
    return False


def launch_is_legal(robot_rect: Rect,
                    launch_triangles: List[Triangle],
                    launch_line_segments: List[Segment],
                    tape_half_width: float) -> bool:
    """
    Check if launching is legal from the given robot position.
    
    A launch is legal if the robot is in a launch zone OR overlapping a launch line.
    
    Args:
        robot_rect: Robot bounding box
        launch_triangles: Launch zone triangles
        launch_line_segments: Launch line segments
        tape_half_width: Half width of launch line tape
        
    Returns:
        True if launching is legal
    """
    return (robot_in_launch_zone(robot_rect, launch_triangles) or 
            robot_overlaps_launch_line(robot_rect, launch_line_segments, tape_half_width))


def launch_is_legal_at(x: float, y: float, 
                        robot_side: float,
                        launch_triangles: List[Triangle],
                        launch_line_segments: List[Segment]) -> bool:
    """
    Check if launching would be legal at a hypothetical position.
    
    Used by AI to find valid shooting positions.
    
    Args:
        x, y: Hypothetical robot center position
        robot_side: Robot side length
        launch_triangles: Launch zone triangles
        launch_line_segments: Launch line segments
        
    Returns:
        True if launching would be legal at this position
    """
    r = robot_rect(x, y, robot_side)
    
    # Check launch zones
    for tri in launch_triangles:
        if rect_intersects_triangle(r, tri):
            return True
    
    # Check launch lines
    for (p1, p2) in launch_line_segments:
        if segment_intersects_rect(p1, p2, r):
            return True
    
    return False


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def distance(p1: Point, p2: Point) -> float:
    """Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to a range."""
    return max(min_val, min(max_val, value))
