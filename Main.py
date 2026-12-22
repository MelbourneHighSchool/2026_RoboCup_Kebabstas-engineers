# This program combines four major systems:
#   1. Left-hand wall-following navigation.
#   2. Colour-floor detection and blocked-floor avoidance.
#   3. LiDAR mapping and side-wall scanning.
#   4. Dual-camera victim/cognitive-target detection, alignment and reporting.
#
# The controller is organised as a state machine. Every Webots
# control cycle performs only the work for the current state, then returns to
# the top of the main loop. This keeps sensors updating while the robot moves.
#
# Main navigation sequence:
#   WAIT --> MOVE --> AFTER_STEP --> direction decision --> TURN --> AFTER_TURN
#
# Token handling temporarily interrupts navigation. The controller stores the
# interrupted navigation state, handles the target, and then resumes it.
#
# Phase 1: one lap of left-hand wall following. The lap is finished when GPS
# says the robot is back near where it started.
# Phase 2: floating walls. Wall following only reaches walls that are joined to
# the one being followed, so after the lap the robot plans routes to every
# unvisited spot beside a wall (or unseen space) until none are left.
#
# 180 degree turns are done as two 90 degree turns. The first 90 is slow and is
# followed by a pause where both cameras check for tokens.

# Imports   
import math
import os
import struct
from collections import Counter, deque
import cv2
import numpy as np
from controller import Robot


# Device Initialisation
robot = Robot()
timestep = int(robot.getBasicTimeStep())
left_motor = robot.getDevice("wheel2 motor")
right_motor = robot.getDevice("wheel1 motor")
for motor in (left_motor, right_motor):
    motor.setPosition(float("inf"))
    motor.setVelocity(0)
left_encoder = left_motor.getPositionSensor()
right_encoder = right_motor.getPositionSensor()
gps = robot.getDevice("gps")
imu = robot.getDevice("imu")
lidar = robot.getDevice("lidar")
colour_sensor = robot.getDevice("colour_sensor")
camera1 = robot.getDevice("camera1")
camera2 = robot.getDevice("camera2")
emitter = robot.getDevice("emitter")
receiver = robot.getDevice("receiver")
if receiver:
    receiver.enable(timestep)
for device in (left_encoder, right_encoder, gps, imu, lidar, colour_sensor, camera1, camera2):
    device.enable(timestep)
print("Emitter ready." if emitter else "WARNING: emitter not found. Token reporting is unavailable.")
print("Receiver ready: the game time left comes from the supervisor." if receiver else "WARNING: receiver not found. Using the simulation clock for the time left.")

# Navigation + Mapping + Controller Settings
MAPSIZE = 241
CELL = 0.01  # 1 char on the map is 1cm
START_X = MAPSIZE // 2
START_Z = MAPSIZE // 2
STEP_ENC = 2.95  # about 6cm
MAX_STEPS = 50000
SPEED = 6.275
BACK_SPEED = 6.275
TURN_FAST = 6.275
TURN_MED = 6.275
TURN_SLOW = 2.0
TURN_TOL = 1.0
UTURN_SPEED = 3.0  # max wheel speed on the first 90 of a 180 (lower = slower)
UTURN_STANDOFF = 0.125  # m: before turning round at a dead end, back off until the end wall is this far ahead so a side camera sees the whole wall (a token on it can be off centre)
UTURN_BACK_MAX = 0.10  # m: furthest to back off for that
FAR_MAX_DIST = 0.26  # m: a target that looks no further than this (from its size) is worth going to even though the wall beside the robot is nearer
FAR_MIN_RADIUS = 5.0  # px: smaller targets are too small to trust
PEEK_BLOCK = 0.035  # m: when turned in to the token, a wall this much nearer than the token is in the way
PEEK_STEP = 2.95  # wheel radians (about 6 cm) to move along the wall before looking at the token at an angle
PEEK_ANGLE = 45  # degrees from the side view to look at the token diagonally
TIP_ERR_PX = 16  # a token this far off centre when it is lost or cannot be centred is only a tip at the edge of the view: turn 45 degrees to look at it
UTURN_ANGLE_LOOK = True  # on a U-turn also stop and look 45 degrees to both sides before finishing the turn
WHEEL_M = 0.0203  # m of travel per wheel radian
UTURN_WAIT = 40  # control cycles to hold still after the first 90 so the cameras can look
TURN_EXIT_SPEED = 3.0  # speed for the first step after any turn so the side cameras get more frames at corners
TURN_EXIT_STEPS = 1  # how many steps after a turn to drive slowly
LEFT_CONE = 15  # lidar rays either side used to check a left turn (was 5). Same width as the front check so a left that looks open really is open after turning
NODE = 6  # cm between route spots (one drive step)
MARGIN = 3  # cm of side room the robot needs when planning a route
WALL_NEAR = 9  # a spot this close (cm) to a wall or unknown space is worth visiting
LAP_AWAY = 0.30  # m the robot must get from the start before coming back counts as a lap
LAP_HOME = 0.10  # m from the start (GPS) that counts as back home
STALL_STEPS = 30  # steps without reaching a new spot before the lap is ended early
GAME_TIME = 480.0  # s, length of the run. Only used when USE_SIM_CLOCK is True
USE_SIM_CLOCK = False  # if the supervisor never sends the game clock, do NOT guess the time from the simulation clock (it ran ahead of the game clock and sent the map with 3 minutes left). Set True to use GAME_TIME anyway
RETURN_MARGIN = 1.0  # the drive home is expected to take this many times the average time per step so far (the average includes the slow token stops, so the real drive home is already quicker than this)
RETURN_EXTRA = 3.0  # s of spare time on top, so the robot is on the start tile before the last MAP_SEND_BEFORE_END s
MAP_SEND_BEFORE_END = 15.0  # s of game time left (from the supervisor): send the map and stop if exploring has not finished
LEAVE_DIST = 0.15  # m the robot must get from the start before coming back to it counts as a return
START_TILE_RADIUS = 0.04  # m from the middle of the start tile (GPS) that counts as standing on it for the exit bonus
USE_LAP_EXIT = True  # exit as soon as the robot passes the start tile with less game time left than one lap takes
STUCK_MOVE = 0.02  # m: a 6 cm step that moved the robot less than this (GPS) means it is jammed
TURN_WATCH_TIME = 1.5  # s between checks that a turn is getting closer to its target
UNSTICK_BACK_DIST = 0.03  # m to reverse when jammed (a bit more each time it happens again)
UNSTICK_TIME = 1.2  # s limit on reversing
GIVE_UP_PLANS = 40  # empty plans in a row before it goes home even though unvisited free spots remain that it cannot reach
GO_HOME_AFTER = 3  # empty plans in a row (10 steps apart) before it decides everything is explored and drives back to the start
LAP_MAX_STEPS = 300  # give up waiting for a lap after this many steps and go on to phase 2
REVISIT_LIMIT = 2  # same spot + heading seen this many times = wall following is going round in circles
LOOP_LIMIT = 3  # same spot + same heading this many times = stuck in a loop, so left stops being the first choice there
KP = 0.04
MAX_CORR = 0.15
SCAN_DIST = 0.095  # side walls closer then this get marked
FRONT_CLEAR = 0.097
STOP_DIST = 0.05
SIDE_CLEAR = 0.096
MIN_STEPS_LEFT = 2  # steps to go after a hole before trying left again
#floor colours (from the sensor readings)
BLACK_MAX = 80
BLUE_MIN, BLUE_OTHER, BLUE_DIFF = 180, 150, 60
GREEN_MIN, GREEN_OTHER, GREEN_DIFF = 170, 160, 45
YEL_R, YEL_G = 170, 170
YEL_B, YEL_RG = 150, 100
BRN_R_MIN, BRN_R_MAX = 210, 255
BRN_G_MIN, BRN_G_MAX = 180, 245
BRN_B_MIN, BRN_B_MAX = 100, 180
BRN_RG, BRN_GB = 50, 40
SILV_MIN, SILV_MAX, SILV_DIFF = 250, 255, 8
PUR_R, PUR_G, PUR_B = 150, 140, 200
PUR_BR, PUR_BG = 25, 60
RED_MIN, RED_OTHER, RED_DIFF = 200, 150, 60
# colour sensor is a bit in front of the gps
FLOOR_OFFSET = 2
# symbol, blocked or not, name for printing
FLOORS = {"black":  {"symbol": "H", "blocked": True,  "hazard": "black hole",     "log": "BLACK FLOOR"}, "brown":  {"symbol": "M", "blocked": False,  "hazard": "brown floor",    "log": "BROWN FLOOR"}, "green":  {"symbol": "G", "blocked": False,  "hazard": "green passage",  "log": "GREEN PASSAGE"}, "yellow": {"symbol": "Y", "blocked": False,  "hazard": "yellow passage", "log": "YELLOW PASSAGE"}, "purple": {"symbol": "P", "blocked": False,  "hazard": "purple passage", "log": "PURPLE PASSAGE"}, "red":    {"symbol": "r", "blocked": False,  "hazard": "red passage",    "log": "RED PASSAGE"}, "silver": {"symbol": "C", "blocked": False, "hazard": "checkpoint",     "log": "SILVER CHECKPOINT"}, "blue":   {"symbol": "B", "blocked": False, "hazard": "blue passage",   "log": "BLUE PASSAGE"},}
for region in FLOORS.values():
    region["cells"] = set()
    region["points"] = set()  # map cells the colour sensor was over (passable floors)
    region["centres"] = set()  # map cells in the middle of the tile ahead when a blocked floor was met
FLOOR_SYMS = {region["symbol"] for region in FLOORS.values()}
# map symbols the route planner may drive through: free floor plus every floor type that is not blocked
PASSABLE = {"."} | {region["symbol"] for region in FLOORS.values() if not region["blocked"]}
#token stuff, distances are from robot centre to the wall
MAX_WALL = 0.12
REPORT_DIST = 0.057  # rules say half a tile (6cm)
APPROACH_DIST = 0.050
APPROACH_MAX = 4.9
APPROACH_SPD = 2.0
LENS_OFFSET = 0.0275  # worked out from the camera pics, it fixes itself while driving
TARGET_R = 0.025  # target is 5cm across
ALIGN_TOL = 3
GAME_REQUEST_EVERY = 0.5  # s of simulation time between "G" (score / game time) requests
GAME_QUIET_AFTER_REPORT = 2.0  # s without any "G" request after a report was sent, so nothing queues up behind it
FAKE_LETTER_MM = None  # size check for fake victims: reject a letter that measures wider than this many mm (None = only log it). Real letters printed in "Size check" show what to set; the lidar 3D check below is always on
MIN_SOLIDITY = 0.40  # a "letter" whose black fills less than this share of its own outline is not a letter (real ones are at least about 0.45): outlines, shadows and rings picked up as a victim
FAKE_SOLIDITY = 0.80  # a letter whose black fills more than this share of its own convex outline is a solid blob, not a real letter (real ones have big gaps, at most about 0.73): a raised letter seen at an angle, its black sides filling the gaps
FAKE_DEPTH = 0.0025  # m: a letter that sticks out of the wall by this much or more is 3D, so a fake victim
PLAQUE_HALF = 0.02  # m either side of the lidar ray that is searched for the letter (plaque is 2 cm wide)
BASE_BAND = 0.03  # m of wall beyond that, on each side, used as the flat-wall reference
FLAT_SIGMA = 0.004  # m: the wall beside the plaque must fit a straight line this well, otherwise the 3D check is skipped
DEPTH_FRAMES = 8  # lidar readings of the same ray needed before the 3D check gives an answer
OFFCENTRE_FRAC = 0.3  # if the token cannot be centred (blocked by a perpendicular wall) read it anyway when it is within this fraction of the image width from the middle
TRIGGER_PX = 10  # wait till its this close to the middle when driving
ALIGN_KP = 0.12
CREEP_MIN = 0.5
CREEP_MAX = 1.5
ALIGN_MAX = 2.5
ALIGN_TIMEOUT = 10  # s of simulation time to get a token centred before giving up on it
LOST_FRAMES = 6
SETTLE = 3
CALIB_MOVE = 0.25
STOP_TIME = 1.3  # need to stop atleast 1s
READ_TIME = 0.4
SCAN_TIMEOUT = 15  # s: the scan along the wall is given up after this long and the token is read from where the robot is
SCAN_MOVE = 0.8  # ~1.6cm each way if rings arent clear
MIN_VOTES = 8
MIN_SHARE = 0.7
HOLD_STEPS = 8
SAVE_PICS = True  # saves camera pics at every stop, turn off for comp
PIC_FOLDER = "camera_frames"
SAME_TOKEN_DIST = 0.05
MAX_TRIES = 2
RING_VALS = {"black": -2, "red": -1, "yellow": 0, "green": 1, "blue": 2}
HAZARDS = {0: "F", 1: "P", 2: "C", 3: "O"}
LABEL_COLOURS = {1: "black", 2: "red", 3: "yellow", 4: "green", 5: "blue"}
# lidar ray index for each side
resolution = lidar.getHorizontalResolution()
RIGHT_IDX = resolution // 4
LEFT_IDX = 3 * resolution // 4
# creep_sign is a guess, it gets corrected the first time
cams = [{"name": "camera1-right", "device": camera1, "side": 1,  "turn": -90, "ray": RIGHT_IDX, "creep_sign": -1, "calibrated": False, "lens_offset": LENS_OFFSET}, {"name": "camera2-left",  "device": camera2, "side": -1, "turn": 90,  "ray": LEFT_IDX, "creep_sign": 1,  "calibrated": False, "lens_offset": LENS_OFFSET},]
#state
grid = [["?"] * MAPSIZE for _ in range(MAPSIZE)]
side_walls = set()
state = "WAIT"
wait_steps = 20
heading = 0.0
target_heading = 0.0
start_heading = None
start_gps = None
passes = 0
pass_steps = 0
total_steps = 0
start_l = 0.0
start_r = 0.0
rev_l = 0.0
rev_r = 0.0
rev_target = 0.0
turn_after = None  # -90 right 90 left
last_hazard = ""
dodging_hole = False
detour_steps = 0
uturn_pending = False  # true while doing the first 90 of a 180
uturn_angle_pending = False  # true when the halfway check has finished and the 45 degree looks should start
uturn_angles = []  # angles (from uturn_base) still to look at
uturn_base = 0.0
uturn_action = 0  # the turn to make once the robot has backed off from the dead end
uturn_start = None
slow_steps = 0  # steps left to drive slowly after a turn
lap_done = False  # phase 1 (one wall-following lap) finished
lap_away = 0.0  # furthest the robot has been from the start (GPS, m)
next_plan_step = 0  # do not plan another route before this total step
route_mode = "wall"  # what the current route is for: wall, any or home
empty_plans = 0  # plans in a row that found nothing left to visit
stall_steps = 0  # steps in a row that did not reach a new spot
map_sent = False  # the map has been submitted
game_time_left = None  # s left in the game, from the supervisor
real_time_left = None  # s left on the real-time timer (the game ends when either timer runs out)
game_score = 0.0  # score from the supervisor
last_game_request = -10.0  # simulation time of the last "G" request
last_report_time = -10.0  # simulation time the last victim/hazard report was sent
last_report_text = "none yet"
saw_time_left = False  # the supervisor has reported more than MAP_SEND_BEFORE_END s left at least once
time_warned = False
returning_home = False  # time is running out: drive back to the start tile so the exit bonus counts
packets_seen = 0
game_info_count = 0  # game information packets received so far
left_start = False  # the robot has been further than LEAVE_DIST from the start since it was last there
loop_start_left = None  # game time left when the robot left the start the first time
loop_time = None  # game seconds the first lap took
exit_sent = False
sim_start_time = None
step_start_gps = None  # GPS at the start of the current 6 cm step
turn_watch = None  # (time, angle error) used to see whether a turn is progressing
stuck_streak = 0  # jams close together in a row
last_stuck_step = -100
unstick_start = None
unstick_time = 0.0
unstick_dist = UNSTICK_BACK_DIST
route_budget = 0  # moves (turns and steps) left before a route is given up as going nowhere
last_reach = 0  # how many spots the last route search could reach (for the console report)
prev_reach = -1  # spots reachable at the previous empty plan
resets_left = 3  # times the list of given-up spots may be cleared
decision_counts = Counter()  # how many times a decision was made at each (spot, heading)
visited = {(0, 0)}  # 6 cm spots the robot has stood on, in the start frame
step_states = Counter()  # (spot, heading) after each step, used to spot circles
travelling = False  # true while driving a planned route to an unvisited spot
route = []  # spots still to drive through
route_goal = None
unreachable = set()  # goals we gave up on
seen_tokens = []  # every token we dealt with already
tok = None
last_summary = -1

#helpers
# Wheel Move
def set_wheels(left_speed, right_speed):
    left_motor.setVelocity(left_speed)
    right_motor.setVelocity(right_speed)
    
# Wrap any angle into the range [0, 360).
def normalize_heading(value):
    return value % 360

# shortest way to turn, eg 270 vs 0 gives -90
def angle_error(target, current):
    return (target - current + 180) % 360 - 180
    
# Snap a noisy IMU heading to the nearest multiple of 90 degrees.
def cardinal(value):
    return normalize_heading(round(value / 90) * 90)

# Reject startup readings containing NaN or infinity.
def imu_is_ready():
    return all(math.isfinite(v) for v in imu.getRollPitchYaw())

def get_absolute_imu_heading():
    return normalize_heading(math.degrees(imu.getRollPitchYaw()[2]))

# left turns are positive
def get_relative_heading():
    if start_heading is None:
        return 0.0
    return normalize_heading(get_absolute_imu_heading() - start_heading)
# Average wheel positions provide a simple one-dimensional movement reference for straight driving, creeping and target approach distances.
def average_encoder():
    return (left_encoder.getValue() + right_encoder.getValue()) / 2

def in_map(x, z):
    return 0 <= x < MAPSIZE and 0 <= z < MAPSIZE

# robot position in the start frame (map x, map z, forward m, right m)
def gps_to_map():
    position = gps.getValues()
    change_x = position[0] - start_gps[0]
    change_z = position[2] - start_gps[1]
    start_angle = math.radians(start_heading)
    forward_x, forward_z = -math.sin(start_angle), -math.cos(start_angle)
    right_x, right_z = math.cos(start_angle), -math.sin(start_angle)
    relative_forward = change_x * forward_x + change_z * forward_z
    relative_right = change_x * right_x + change_z * right_z
    map_x = START_X + round(relative_forward / CELL)
    map_z = START_Z + round(relative_right / CELL)
    return map_x, map_z, relative_forward, relative_right

# drives forward and steers back onto the heading
# Proportional heading correction: slow one wheel slightly until the current
# IMU heading returns to the cardinal heading captured at step start.

def drive_straight(speed, hold_heading):
    correction = angle_error(hold_heading, heading) * KP
    correction = max(-MAX_CORR, min(MAX_CORR, correction))
    if correction > 0:
        set_wheels(speed - correction, speed)
    else:
        set_wheels(speed, speed + correction)

# spins on the spot, returns true once its facing the right way
# max_speed optionally caps the spin speed (used for the slow first half of a 180)
def turn_toward(goal_heading, max_speed=None):
    error = angle_error(goal_heading, heading)
    if abs(error) < TURN_TOL:
        set_wheels(0, 0)
        return True
    if abs(error) < 10:
        speed = TURN_SLOW
    elif abs(error) < 30:
        speed = TURN_MED
    else:
        speed = TURN_FAST
    if max_speed is not None:
        speed = min(speed, max_speed)
    set_wheels(-speed, speed) if error > 0 else set_wheels(speed, -speed)
    return False

# Floor Colour Tiles
FORWARD_CELL = {0: (1, 0), 90: (0, -1), 180: (-1, 0), 270: (0, 1)}

# Remember where the colour sensor saw this floor, for the map bonus. A blocked floor (hole) is met
# at its near edge, so its tile is the 12 cm ahead; a passable one is sampled all the way across.
def record_floor(name):
    map_x, map_z, _, _ = gps_to_map()
    fx, fz = FORWARD_CELL[int(cardinal(heading))]
    region = FLOORS[name]
    if region["blocked"]:
        region["centres"].add((map_x + (FLOOR_OFFSET + 6) * fx, map_z + (FLOOR_OFFSET + 6) * fz))
    else:
        region["points"].add((map_x + FLOOR_OFFSET * fx, map_z + FLOOR_OFFSET * fz))

# Read the single colour-sensor pixel and return an RGB tuple.
def read_colour():
    image = colour_sensor.getImage()
    width = colour_sensor.getWidth()
    return (colour_sensor.imageGetRed(image, width, 0, 0), colour_sensor.imageGetGreen(image, width, 0, 0), colour_sensor.imageGetBlue(image, width, 0, 0))

# brown goes before yellow cause swamps pass the yellow check too
# Apply calibrated channel limits and dominance tests. Return a floor name or
# None for ordinary traversable floor.
def classify_floor(red, green, blue):
    if red < BLACK_MAX and green < BLACK_MAX and blue < BLACK_MAX:
        return "black"
    if (blue >= BLUE_MIN and red <= BLUE_OTHER and green <= BLUE_OTHER and blue >= red + BLUE_DIFF and blue >= green + BLUE_DIFF):
        return "blue"
    if (green >= GREEN_MIN and red <= GREEN_OTHER and blue <= GREEN_OTHER and green >= red + GREEN_DIFF and green >= blue + GREEN_DIFF):
        return "green"
    if (BRN_R_MIN <= red <= BRN_R_MAX and BRN_G_MIN <= green <= BRN_G_MAX and BRN_B_MIN <= blue <= BRN_B_MAX and abs(red - green) <= BRN_RG and green >= blue + BRN_GB):
        return "brown"
    if (red >= YEL_R and green >= YEL_G and blue <= YEL_B and abs(red - green) <= YEL_RG):
        return "yellow"
    if (max(red, green, blue) - min(red, green, blue) <= SILV_DIFF and SILV_MIN <= (red + green + blue) / 3 <= SILV_MAX):
        return "silver"
    if (red >= PUR_R and green <= PUR_G and blue >= PUR_B and blue >= red + PUR_BR and blue >= green + PUR_BG):
        return "purple"
    if (red >= RED_MIN and green <= RED_OTHER and blue <= RED_OTHER and red >= green + RED_DIFF and red >= blue + RED_DIFF):
        return "red"
    return None

# Convenience check used during target creeping/approach to stop before any
# currently blocked floor type.
def blocked_floor_detected():
    name = classify_floor(*read_colour())
    return name is not None and FLOORS[name]["blocked"]

# Merge the saved coordinate sets of every floor type whose blocked flag is
# currently True.
def blocked_cells():
    cells = set()
    for region in FLOORS.values():
        if region["blocked"]:
            cells |= region["cells"]
    return cells

# checks the next 12cm (1 tile forward) in that direction for known bad floor
# Project a 12 cm centreline from the robot in a proposed relative direction.
# Reject the direction if any projected 1 cm cell is known blocked floor.
def direction_has_blocked_floor(turn_amount):
    map_x, map_z, _, _ = gps_to_map()
    angle = math.radians(-normalize_heading(heading + turn_amount))
    blocked = blocked_cells()
    for distance in range(1, 13):
        cell = (map_x + round(distance * math.cos(angle)), map_z + round(distance * math.sin(angle)))
        if cell in blocked:
            return True
    return False

# paints the floor colour forward on the map till it hits a wall
# Paint a nine-cell-wide semantic strip ahead of the colour-sensor detection.
# Expansion stops at walls, unknown space or another map symbol so the code does
# not blindly label unseen space as hazardous floor.
def mark_floor_region(detected_x, detected_z, robot_heading, name):
    region = FLOORS[name]
    symbol, saved_cells = region["symbol"], region["cells"]
    forward_x, forward_z, side_x, side_z = {0:   (1, 0, 0, 1), 90:  (0, -1, 1, 0), 180: (-1, 0, 0, 1), 270: (0, 1, 1, 0),}[int(cardinal(robot_heading))]
    for side_offset in range(-4, 5):
        line_x = detected_x + FLOOR_OFFSET * forward_x + side_offset * side_x
        line_z = detected_z + FLOOR_OFFSET * forward_z + side_offset * side_z
        for forward_offset in range(15):
            x = line_x + forward_offset * forward_x
            z = line_z + forward_offset * forward_z
            if not in_map(x, z):
                break
            cell = grid[z][x]
            if cell == ".":
                saved_cells.add((x, z))
                grid[z][x] = symbol
            elif cell == symbol:
                saved_cells.add((x, z))
            else:
                break
    print(f"Known {region['hazard']} cells:", len(saved_cells))

# LIDAR HELPERS

# The lidar only changes once per control cycle, so read it once and reuse it (every call copies 2000+ numbers).
cycle_id = 0
range_cache = (-1, None)
def get_range_image():
    global range_cache
    if range_cache[0] != cycle_id:
        range_cache = (cycle_id, lidar.getRangeImage())
    return range_cache[1]

# Lidar (layer 2 most reliable)
def get_layer_2():
    return get_range_image()[2 * resolution:3 * resolution]
    
# closest reading around that ray
# Return the nearest finite reading around a direction. Minimum distance is used
# for conservative collision safety.
def sector_distance(centre_index, width=15):
    layer = get_layer_2()
    values = [layer[(centre_index + offset) % resolution] for offset in range(-width, width + 1)]
    values = [v for v in values if math.isfinite(v)]
    return min(values) if values else float("inf")

def get_front_lidar():
    return sector_distance(0)

def get_right_lidar():
    return sector_distance(RIGHT_IDX)

def get_back_lidar():
    return sector_distance(resolution // 2)

def get_left_lidar():
    return sector_distance(LEFT_IDX)

def get_left_turn_clearance():
    return sector_distance(LEFT_IDX, width=LEFT_CONE)

# Use a narrow two-ray neighbourhood for accurate perpendicular distance to the
# wall associated with a side camera.
def side_wall_distance(camera):
    return sector_distance(camera["ray"], width=2)

# The wall right where the camera is looking. A token that is off centre (half wall at a U-turn, beside a
# perpendicular wall) is not on the wall straight out of the side, so the sideways ray can hit something
# else far away. Look along the ray that points at the token (both ways, as the creep direction may not be
# calibrated yet) and use the nearest wall found there.
def wall_toward_token(camera, error_px):
    perpendicular = side_wall_distance(camera)
    if abs(error_px) < 3:
        return perpendicular
    f = (camera["device"].getWidth() / 2) / math.tan(camera["device"].getFov() / 2)
    shift = int(round(math.atan(abs(error_px) / f) * resolution / (2 * math.pi)))
    found = [sector_distance((camera["ray"] + sign * shift) % resolution, width=2) for sign in (1, -1)]
    found = [d for d in found if math.isfinite(d) and d <= MAX_WALL]
    if math.isfinite(perpendicular) and perpendicular <= MAX_WALL:
        found.append(perpendicular)
    return min(found) if found else perpendicular

# Each finite LiDAR ray marks free space along its path and a wall at its end.
# Semantic floor symbols are restored afterwards so wall updates cannot erase
# previously classified floor regions.
# mapping - free space along each ray and a wall where it ends
# Convert every layer-2 LiDAR ray from robot-relative polar coordinates into
# grid coordinates using the current relative heading.
# cells that are no longer '?', so the free-space marking only has to look at new cells
known = np.zeros((MAPSIZE, MAPSIZE), bool)

def scan_map(map_x, map_z, robot_heading, mark_scanned=False):
    layer = np.asarray(get_layer_2(), dtype=np.float64)
    index = np.nonzero(np.isfinite(layer))[0]
    if len(index) == 0:
        return
    distance = layer[index]
    angle = math.radians(-robot_heading) + index * 2 * math.pi / resolution
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    # free space along every ray (all rays at once)
    ray = np.arange(int(distance.max() / (CELL / 2)) + 1) * (CELL / 2)
    xs = map_x + np.rint(ray[None, :] * cos_a[:, None] / CELL).astype(np.int64)
    zs = map_z + np.rint(ray[None, :] * sin_a[:, None] / CELL).astype(np.int64)
    keep = (ray[None, :] < (distance[:, None] - CELL)) & (xs >= 0) & (xs < MAPSIZE) & (zs >= 0) & (zs < MAPSIZE)
    xs, zs = xs[keep], zs[keep]
    fresh = ~known[zs, xs]
    if fresh.any():
        for code in np.unique(zs[fresh] * MAPSIZE + xs[fresh]).tolist():
            z, x = divmod(code, MAPSIZE)
            grid[z][x] = "."
            known[z, x] = True
    # where each ray ends there is a wall (unless the cell is known floor of a special colour)
    end_x = map_x + np.rint(distance * cos_a / CELL).astype(np.int64)
    end_z = map_z + np.rint(distance * sin_a / CELL).astype(np.int64)
    for i, x, z, d in zip(index.tolist(), end_x.tolist(), end_z.tolist(), distance.tolist()):
        if 0 <= x < MAPSIZE and 0 <= z < MAPSIZE:
            if grid[z][x] not in FLOOR_SYMS:
                grid[z][x] = "#"
            known[z, x] = True
            if mark_scanned and d <= SCAN_DIST and i in (RIGHT_IDX, LEFT_IDX):
                side_walls.add((x, z))

# Directions are considered in fixed priority: left, front, right, back. A
# direction must satisfy LiDAR clearance and contain no mapped blocked floor.
# Navigation - left hand rule: left, front, right, back
# Measure all four cardinal directions, print the evidence and return a relative
# turn amount: +90 left, 0 straight, -90 right. The Back choice intentionally
# returns -90 first; a later boundary decision completes the staged turnaround.
# uturn_pending is set when Back is chosen so the first 90 is slow and followed
# by a token check.
def choose_boundary_direction():
    global uturn_pending
    clearances = {"Left":  (get_left_turn_clearance(), SIDE_CLEAR, 90), "Front": (get_front_lidar(), FRONT_CLEAR, 0), "Right": (get_right_lidar(), SIDE_CLEAR, -90), "Back":  (get_back_lidar(), SIDE_CLEAR, 180),}
    safe = {}
    print()
    print("Boundary-following decision")
    print("Current heading:", round(normalize_heading(heading), 2))
    for name, (clearance, needed, turn) in clearances.items():
        has_hole = direction_has_blocked_floor(turn)
        safe[name] = clearance >= needed and not has_hole
        print(f"{name}:", round(clearance, 4), "m | hole:", has_hole, "| safe:", safe[name])
    # loop guard: if we keep deciding at the same spot and heading, try left last
    map_x, map_z, _, _ = gps_to_map()
    key = (round(map_x / 4), round(map_z / 4), int(cardinal(heading)))
    decision_counts[key] += 1
    order = [("Left", 90, "turn left"), ("Front", 0, "continue straight"), ("Right", -90, "turn right"), ("Back", -90, "turn around")]
    if decision_counts[key] >= LOOP_LIMIT:
        print("Loop detected (decision", decision_counts[key], "here): trying left last.")
        order = order[1:] + order[:1]
    for name, decision, text in order:
        if safe[name]:
            print(f"Decision: {text}.")
            uturn_pending = (name == "Back")
            return decision  # back turns right first, next decision does the rest
    print("Decision: no safe direction.")
    uturn_pending = False
    return None

# Capture encoder baselines and the nearest cardinal heading, then enter MOVE.
def start_new_step():
    global state, target_heading, start_l, start_r, step_start_gps
    step_start_gps = gps.getValues()
    start_l = left_encoder.getValue()
    start_r = right_encoder.getValue()
    target_heading = cardinal(heading)
    state = "MOVE"

# Convert a relative turn request into an absolute target heading in the
# controller's start-relative coordinate system.
def start_turn(turn_amount):
    global state, target_heading, turn_watch
    turn_watch = None
    current = cardinal(heading)
    target_heading = normalize_heading(current + turn_amount)
    print("Starting turn:", round(current, 2), "degrees to", round(target_heading, 2), "degrees")
    state = "TURN"

# Lack of progress from the system: the wheels turn but the robot does not get anywhere
# (jammed on a wall corner, a half wall, another robot). Back off, then turn a different way.
def begin_unstick(reason):
    global state, stuck_streak, last_stuck_step, unstick_start, unstick_time, unstick_dist, travelling
    set_wheels(0, 0)
    stuck_streak = stuck_streak + 1 if total_steps - last_stuck_step < 10 else 1
    last_stuck_step = total_steps
    if travelling:
        unreachable.add(route_goal)
        travelling = False
        route.clear()
    unstick_dist = UNSTICK_BACK_DIST + 0.015 * min(stuck_streak - 1, 4)
    unstick_start = gps.getValues()
    unstick_time = robot.getTime()
    print()
    print("LACK OF PROGRESS (stuck):", reason, "| jams in a row:", stuck_streak)
    state = "UNSTICK_BACK"

# Stop immediately after blocked floor is detected, remember how much of the current movement occurred, and prepare to reverse at least 0.5 encoder radians before performing a forced right turn.
def begin_floor_avoidance(average_change, hazard_name):
    global state, rev_target, rev_l, rev_r
    global turn_after, dodging_hole, detour_steps, last_hazard
    global travelling
    travelling = False
    route.clear()
    set_wheels(0, 0)
    last_hazard = hazard_name
    rev_target = max(average_change, 0.5)
    rev_l = left_encoder.getValue()
    rev_r = right_encoder.getValue()
    turn_after = -90
    dodging_hole = True
    detour_steps = 0
    state = "REVERSE"

# Floating walls: left-hand wall following only ever touches walls that are
# joined together, so it can circle a free-standing wall for ever and never see
# the other side of it. When it goes round in circles we plan a route (breadth
# first search on 6 cm spots) to the nearest unvisited spot beside a wall.
STEP_HEADING = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}

# robot spot in 6 cm units, start frame
def current_node():
    map_x, map_z, _, _ = gps_to_map()
    return (round((map_x - START_X) / NODE), round((map_z - START_Z) / NODE))

# one 6 cm step between neighbouring spots: centre line must be known free,
# no wall beside it (MARGIN) and no wall just past the end
def edge_is_free(a, b, margin=None):
    if margin is None:
        margin = MARGIN
    dx, dz = b[0] - a[0], b[1] - a[1]
    px, pz = -dz, dx
    x0, z0 = START_X + a[0] * NODE, START_Z + a[1] * NODE
    for t in range(NODE + 1):
        x, z = x0 + t * dx, z0 + t * dz
        if not in_map(x, z) or grid[z][x] not in PASSABLE:
            return False
        for s in range(-margin, margin + 1):
            sx, sz = x + s * px, z + s * pz
            if in_map(sx, sz) and grid[sz][sx] == "#":
                return False
    for t in range(NODE + 1, NODE + 4):
        x, z = x0 + t * dx, z0 + t * dz
        if in_map(x, z) and grid[z][x] == "#":
            return False
    return True

# spots next to a wall (or unseen space) are where tokens can be
def worth_visiting(node):
    cx, cz = START_X + node[0] * NODE, START_Z + node[1] * NODE
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        for r in range(1, WALL_NEAR + 1):
            x, z = cx + r * dx, cz + r * dz
            if in_map(x, z) and grid[z][x] in ("#", "?"):
                return True
    return False

# what counts as a goal: wall = unvisited spot beside a wall or unseen space,
# any = unvisited spot on a 12 cm lattice (open floor), home = the given spot
def is_target(node, mode, goal):
    if mode == "home":
        return node == goal
    if node in visited or node in unreachable:
        return False
    if mode == "wall":
        return worth_visiting(node)
    return node[0] % 2 == 0 and node[1] % 2 == 0

# nearest goal as a list of spots (None if there isn't one)
def plan_route(mode="wall", goal=None, margin=None):
    global last_reach
    start = current_node()
    previous = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node != start and is_target(node, mode, goal):
            path = []
            while node != start:
                path.append(node)
                node = previous[node]
            last_reach = len(previous)
            return path[::-1]
        for step in STEP_HEADING:
            nxt = (node[0] + step[0], node[1] + step[1])
            if nxt not in previous and edge_is_free(node, nxt, margin):
                previous[nxt] = node
                queue.append(nxt)
    last_reach = len(previous)
    return None

# try the normal side margin first, then a slightly tighter one
def plan_any_margin(mode, goal=None):
    for margin in (MARGIN, max(1, MARGIN - 1)):
        path = plan_route(mode, goal, margin)
        if path is not None:
            return path
    return None

# known free open spots on the 12 cm lattice that the robot has not stood on (for the console report)
def count_unvisited_free():
    count = 0
    for nx in range(-20, 21):
        for nz in range(-20, 21):
            if (nx, nz) in visited or nx % 2 or nz % 2:
                continue
            x, z = START_X + nx * NODE, START_Z + nz * NODE
            if not in_map(x, z) or grid[z][x] not in PASSABLE:
                continue
            if any(in_map(x + dx, z + dz) and grid[z + dz][x + dx] == "#" for dx in range(-MARGIN, MARGIN + 1) for dz in range(-MARGIN, MARGIN + 1)):
                continue
            count += 1
    return count

# one move along the route (a turn or a step), False when the route is over
def follow_route():
    global travelling, route_goal, route_budget
    here = current_node()
    visited.add(here)
    if here in route:
        del route[:route.index(here) + 1]
    if not route:
        travelling = False
        return False
    route_budget -= 1
    if route_budget < 0:
        # shuffling about without getting there (lack of progress): give this goal up
        print("Route is taking too long, giving up on spot", route_goal)
        unreachable.add(route_goal)
        route.clear()
        travelling = False
        return False
    delta = (route[0][0] - here[0], route[0][1] - here[1])
    if delta not in STEP_HEADING:
        # drifted off the route, plan again from here
        path = plan_route(route_mode, (0, 0) if route_mode == "home" else None)
        if not path:
            travelling = False
            return False
        route[:] = path
        route_goal = path[-1]
        delta = (route[0][0] - here[0], route[0][1] - here[1])
    error = angle_error(STEP_HEADING[delta], cardinal(heading))
    if abs(error) > 45:
        start_turn(90 if error > 0 else -90)
        return True
    if get_front_lidar() < FRONT_CLEAR or direction_has_blocked_floor(0):
        print("Route blocked, giving up on spot", route_goal)
        unreachable.add(route_goal)
        route.clear()
        travelling = False
        return False
    start_new_step()
    return True

# called when it is time to go somewhere new, True if the state changed.
# Order of preference: unvisited spots beside walls (floating walls), then any
# unvisited open floor, then (after nothing is left three times in a row) home.
def start_exploring():
    global travelling, route_goal, route_mode, uturn_pending, next_plan_step, empty_plans, resets_left, route_budget, prev_reach
    uturn_pending = False
    mode = "wall"
    path = plan_any_margin("wall")
    if path is None:
        mode = "any"
        path = plan_any_margin("any")
    if path is None:
        empty_plans += 1
        next_plan_step = total_steps + 10
        free_left = count_unvisited_free()
        print("No route found | spots reachable:", last_reach, "| unvisited free spots left:", free_left, "| given up on:", len(unreachable), "| empty plans:", empty_plans)
        if unreachable and resets_left > 0:
            resets_left -= 1
            unreachable.clear()
            next_plan_step = total_steps
            print("Cleared the given-up spots to try them again.")
            return False
        # nothing left, or the reachable area has stopped growing (the rest is cut off, e.g. behind a hole)
        stable = last_reach == prev_reach
        prev_reach = last_reach
        limit = GO_HOME_AFTER if (free_left == 0 or stable) else GIVE_UP_PLANS
        if empty_plans < limit:
            print("Wall following for now, looking again in 10 steps.")
            return False
        if current_node() == (0, 0):
            finish("everything reachable has been visited and the robot is back at the start")
            return True
        mode = "home"
        path = plan_any_margin("home", (0, 0))
        if path is None:
            finish("everything reachable has been visited (no route back to the start)")
            return True
        print("Going back to the start.")
    else:
        empty_plans = 0
    route[:] = path
    route_goal = path[-1]
    route_mode = mode
    route_budget = 3 * len(path) + 10
    travelling = True
    print("Heading for", mode, "spot", route_goal, "|", len(path), "steps away")
    if follow_route():
        return True
    travelling = False
    return False

# printing the map
# Copy the persistent map so temporary display symbols S, R and W do not alter
# stored occupancy. Only the bounding rectangle containing known cells is
# printed, with a two-cell margin.
def print_map(robot_x, robot_z):
    display = [row.copy() for row in grid]
    for x, z in side_walls:
        if in_map(x, z) and display[z][x] == "#":
            display[z][x] = "W"
    for region in FLOORS.values():
        for x, z in region["cells"]:
            if in_map(x, z):
                display[z][x] = region["symbol"]
    display[START_Z][START_X] = "S"
    if in_map(robot_x, robot_z):
        display[robot_z][robot_x] = "R"
    known = [(r, c) for r in range(MAPSIZE) for c in range(MAPSIZE) if display[r][c] != "?"]
    if not known:
        print("No map data was recorded.")
        return
    top = max(0, min(r for r, _ in known) - 2)
    bottom = min(MAPSIZE - 1, max(r for r, _ in known) + 2)
    left = max(0, min(c for _, c in known) - 2)
    right = min(MAPSIZE - 1, max(c for _, c in known) + 2)
    print()
    print("========================================")
    print("HAZARD-AWARE BOUNDARY MAP")
    print("? unknown | . free | # wall | W scanned wall | S start | R robot")
    print("H black hole | M brown floor | C checkpoint")
    print("Y yellow | G green | P purple | r red passage")
    print("========================================")
    for row in range(top, bottom + 1):
        print("".join(display[row][left:right + 1]))
    print("========================================")
    
# Map bonus (Erebus): the maze as a matrix of strings. Every 6 cm quarter tile is a cell at odd/odd
# positions, wall edges sit between them (odd/even) and wall vertices at even/even. Walls are 1, hole 2,
# swamp 3, checkpoint 4, start tile 5, connection tiles b/p/r/g/y, victims and hazards their letter.
# Rows run along the robot's right and columns along its forward direction at the start, which is a
# normal top-down view turned by a multiple of 90 degrees (allowed).
TILE_CODES = {"black": "2", "brown": "3", "silver": "4", "blue": "b", "purple": "p", "red": "r", "green": "g", "yellow": "y"}

# Walls sit on lines 12 cm apart. If the robot did not start exactly in the middle of its tile, work out
# how far the lines are from where we expect them (6 cm from the start, then every 12 cm).
def phase_shift(offsets):
    c = sum(math.cos(2 * math.pi * (v - 6) / 12) for v in offsets) / len(offsets)
    s_ = sum(math.sin(2 * math.pi * (v - 6) / 12) for v in offsets) / len(offsets)
    if math.hypot(c, s_) < 0.15:
        return 0.0
    return math.atan2(s_, c) / (2 * math.pi) * 12

# lowest/highest tile line (units of 6 cm, always an even number) that walls were seen on
def map_span(offsets):
    low = 2 * round(((min(offsets) + 6) / 6) / 2)
    high = 2 * round(((max(offsets) + 6) / 6) / 2)
    return low, (high if high > low else low + 2)

# a wall edge: lidar hits cover at least 5 of the 7 cells along a 6 cm edge, 4 of them in a row
# (a wall meeting this edge at right angles only touches the end of the window)
def edge_has_wall(cx, cz, along_x):
    seen = set()
    for t in range(-3, 4):
        for s_ in (-1, 0, 1):
            x, z = (cx + t, cz + s_) if along_x else (cx + s_, cz + t)
            if in_map(x, z) and grid[z][x] == "#":
                seen.add(t)
    run = best = 0
    for t in range(-3, 4):
        run = run + 1 if t in seen else 0
        best = max(best, run)
    return len(seen) >= 5 and best >= 4

def build_map_matrix():
    walls = {(x, z) for z in range(MAPSIZE) for x in range(MAPSIZE) if grid[z][x] == "#"}
    # ignore stray single lidar hits so they do not stretch the map
    solid = [(x, z) for (x, z) in walls if sum((x + dx, z + dz) in walls for dx in range(-2, 3) for dz in range(-2, 3)) >= 5]
    if not solid:
        return None
    sx = phase_shift([x - START_X for x, z in solid])
    sz = phase_shift([z - START_Z for x, z in solid])
    ux0, ux1 = map_span([x - START_X - sx for x, z in solid])
    uz0, uz1 = map_span([z - START_Z - sz for x, z in solid])
    cols, rows = 2 * (ux1 - ux0) + 1, 2 * (uz1 - uz0) + 1
    matrix = [["0"] * cols for _ in range(rows)]
    # walls: only on tile lines (every 4th row/column), edges first, then the vertices they touch
    for i in range(rows):
        for j in range(cols):
            if i % 2 == j % 2:
                continue
            if (i % 2 == 0 and i % 4) or (j % 2 == 0 and j % 4):
                continue
            cx = round(START_X + sx + 3 * j + 6 * ux0 - 6)
            cz = round(START_Z + sz + 3 * i + 6 * uz0 - 6)
            if edge_has_wall(cx, cz, along_x=(i % 2 == 0)):
                matrix[i][j] = "1"
    for i in range(0, rows, 2):
        for j in range(0, cols, 2):
            if any(0 <= i + di < rows and 0 <= j + dj < cols and matrix[i + di][j + dj] == "1" for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                matrix[i][j] = "1"
    def tile_of(cell, origin, shift):
        return int((cell - origin - shift + 6) // 12)
    # tiles: obstacles (lidar hits well inside a tile), blocked floors (hole), passable floors (sampled)
    labels = {}
    votes = Counter()
    for name, region in FLOORS.items():
        for x, z in region["points"]:
            votes[(tile_of(x, START_X, sx), tile_of(z, START_Z, sz), name)] += 1
    for (tx, tz, name), n in votes.items():
        if n >= 4 and n > labels.get((tx, tz), (0, None))[0]:
            labels[(tx, tz)] = (n, name)
    labels = {tile: TILE_CODES[name] for tile, (n, name) in labels.items() if name in TILE_CODES}
    for name, region in FLOORS.items():
        for x, z in region["centres"]:
            if name in TILE_CODES:
                labels[(tile_of(x, START_X, sx), tile_of(z, START_Z, sz))] = TILE_CODES[name]
    inside = Counter()
    for x, z in solid:
        lx, lz = (x - START_X - sx + 6) % 12, (z - START_Z - sz + 6) % 12
        if 2 < lx < 10 and 2 < lz < 10:
            inside[(tile_of(x, START_X, sx), tile_of(z, START_Z, sz))] += 1
    for tile, n in inside.items():
        if n >= 8:
            labels[tile] = "x"
    for (tx, tz), code in labels.items():
        kx, kz = tx - ux0 // 2, tz - uz0 // 2
        for i in (4 * kz + 1, 4 * kz + 3):
            for j in (4 * kx + 1, 4 * kx + 3):
                if 0 <= i < rows and 0 <= j < cols:
                    matrix[i][j] = code
    # start tile
    for i in (-2 * uz0 + 1, -2 * uz0 + 3):
        for j in (-2 * ux0 + 1, -2 * ux0 + 3):
            if 0 <= i < rows and 0 <= j < cols:
                matrix[i][j] = "5"
    # reported tokens go on the wall edge they were read from
    angle = math.radians(start_heading)
    forward = (-math.sin(angle), -math.cos(angle))
    right = (math.cos(angle), -math.sin(angle))
    for entry in seen_tokens:
        if entry["status"] != "reported" or not entry["type"]:
            continue
        dx, dz = entry["x"] - start_gps[0], entry["z"] - start_gps[1]
        f_cm = (dx * forward[0] + dz * forward[1]) * 100 - sx
        r_cm = (dx * right[0] + dz * right[1]) * 100 - sz
        n_f = entry["nx"] * forward[0] + entry["nz"] * forward[1]
        n_r = entry["nx"] * right[0] + entry["nz"] * right[1]
        u_f, u_r = (f_cm + 6) / 6, (r_cm + 6) / 6
        if abs(n_f) >= abs(n_r):
            # wall across the forward direction: a vertical edge (even column, odd row)
            j = 2 * (2 * round(u_f / 2) - ux0)
            i = 2 * math.floor(2 * (u_r - uz0) / 2) + 1
        else:
            i = 2 * (2 * round(u_r / 2) - uz0)
            j = 2 * math.floor(2 * (u_f - ux0) / 2) + 1
        if 0 <= i < rows and 0 <= j < cols:
            old = matrix[i][j]
            matrix[i][j] = entry["type"] if old in ("0", "1") else old + entry["type"]
    return matrix

# send the map, ask for it to be marked, then the exit message that makes it count
def send_map(reason):
    global map_sent
    if map_sent:
        return
    map_sent = True
    if emitter is None:
        print("MAP NOT SENT: emitter device is unavailable")
        return
    matrix = build_map_matrix()
    if matrix is None:
        print("MAP NOT SENT: no walls have been mapped yet")
        return
    rows, cols = len(matrix), len(matrix[0])
    emitter.send(struct.pack("2i", rows, cols) + ",".join(cell for row in matrix for cell in row).encode("utf-8"))
    emitter.send(struct.pack("c", b"M"))
    emitter.send(struct.pack("c", b"E"))
    print()
    print("MAP SENT (" + reason + ") |", rows, "rows x", cols, "columns")
    for row in matrix:
        print(" ".join(row))

# Game information from the Erebus supervisor: "G", score, game time left, real time left (older
# versions leave out the real time). Swamps make the game clock run faster than the simulation
# clock, which is why the robot cannot work out the time left by itself.
# The supervisor only sends the score and the game time left when the robot asks for them: one byte, "G".
# Asked every control cycle and read the way the working controller does it: the reply is 16 bytes,
# "G", the score (float) and the game seconds left (int). "L" means lack of progress.
# The supervisor answers every "G" and handles what the robot sends one message at a time, so asking every control cycle
# (and again while a victim report is going out) piles messages up in front of the reports. The game information is only
# asked for twice a second, never while a token is being handled, and not for a moment after a report was sent.
def ask_remaining_time():
    global last_game_request
    if emitter is None or receiver is None:
        return
    now = robot.getTime()
    if tok is not None or state.startswith("TOKEN") or now - last_report_time < GAME_QUIET_AFTER_REPORT:
        return
    if now - last_game_request < GAME_REQUEST_EVERY:
        return
    last_game_request = now
    emitter.send(struct.pack("c", b"G"))

def receive():
    global game_time_left, game_score, packets_seen, game_info_count
    if receiver is None:
        return
    while receiver.getQueueLength() > 0:
        # newer Webots has getBytes(); older ones return bytes (or a str) from getData()
        data = receiver.getBytes() if hasattr(receiver, "getBytes") else receiver.getData()
        if isinstance(data, str):
            data = data.encode("latin-1", errors="replace")
        data = bytes(data)
        receiver.nextPacket()
        packets_seen += 1
        if packets_seen <= 3:
            print(f"Supervisor packet {packets_seen}: {len(data)} bytes, starts {data[:1]!r}, hex {data[:20].hex()}")
        if len(data) == 16:
            tag, score, seconds_left = struct.unpack("c3xfi4x", data)
            if tag == b"G":
                if game_info_count > 0 and abs(score - game_score) > 0.01:
                    print(f"SCORE: {game_score:.0f} -> {score:.0f} | last report: {last_report_text} | game time left {seconds_left} s")
                game_score, game_time_left = score, seconds_left
                game_info_count += 1
                if game_info_count == 1:
                    print(f"Game information is arriving: score {game_score:.0f}, game time left {game_time_left} s.")
        elif len(data) == 1 and data == b"L":
            print("[LOP] Lack of progress detected")

def read_supervisor():
    ask_remaining_time()
    receive()

# seconds of game time left according to the supervisor (None if it has not said)
def time_left():
    if game_time_left is None:
        return None
    return min(t for t in (game_time_left, real_time_left) if t is not None)

# True once the supervisor says MAP_SEND_BEFORE_END seconds or less are left
def time_nearly_up():
    global saw_time_left, time_warned
    left = time_left()
    if left is not None:
        if left > MAP_SEND_BEFORE_END:
            saw_time_left = True  # so a 0 sent before the game starts does not count
        return saw_time_left and left <= MAP_SEND_BEFORE_END
    if not time_warned and robot.getTime() > 5:
        time_warned = True
        if USE_SIM_CLOCK:
            print("No game clock from the supervisor (packets seen:", packets_seen, "): using the simulation clock.")
        else:
            print("WARNING: no game clock from the supervisor (packets seen:", packets_seen, "). The map will only be sent when exploring finishes.")
    return USE_SIM_CLOCK and (robot.getTime() - (sim_start_time or 0)) >= GAME_TIME - MAP_SEND_BEFORE_END

# Exit bonus: the robot must be on the start tile when the exit message is sent. When the time left is
# only just enough to drive home, stop exploring and go back.
def check_return_home():
    global travelling, route_goal, route_mode, route_budget, returning_home
    left = time_left()
    if (returning_home and travelling) or left is None or not saw_time_left or start_heading is None:
        return False
    if left > 150:
        return False
    if current_node() == (0, 0):
        need = 0.0
        path = []
    else:
        path = plan_any_margin("home", (0, 0))
        if path is None:
            return False
        per_step = max(robot.getTime() - (sim_start_time or 0), 1.0) / max(total_steps, 1)
        need = len(path) * per_step * RETURN_MARGIN
    if left > need + RETURN_EXTRA + MAP_SEND_BEFORE_END:
        return False
    returning_home = True
    print(f"{left:.0f} s left and about {need:.0f} s needed to get home: going back to the start tile for the exit bonus.")
    if not path:
        finish("time is nearly up and the robot is on the start tile")
        return True
    route[:] = path
    route_goal = path[-1]
    route_mode = "home"
    route_budget = 4 * len(path) + 20
    travelling = True
    return True

# Exit bonus, second way: whenever the robot is back on the start tile and there is less game time left than the
# first lap took (so it could not do another lap), send the map and the exit message right there. The robot has to
# be on the start tile when the exit message is sent, so this takes the chance as it passes.
def back_to_start():
    global left_start, loop_time, loop_start_left, exit_sent
    left = time_left()
    if not USE_LAP_EXIT or exit_sent or state in ("WAIT", "FINISHED") or start_gps is None or left is None or not saw_time_left:
        return
    position = gps.getValues()
    away = math.hypot(position[0] - start_gps[0], position[2] - start_gps[1])
    if away > START_TILE_RADIUS:
        if not left_start and away >= LEAVE_DIST:
            left_start = True
            if loop_start_left is None:
                loop_start_left = left
        return
    if not left_start:
        return
    left_start = False  # one check per return: it has to leave again before the next
    if loop_time is None:
        loop_time = max(loop_start_left - left, 1)
        print(f"Back at the start. The first lap took {loop_time:.0f} s of game time.")
    print(f"Back at the start | game time left: {left} s | lap time: {loop_time:.0f} s")
    if left <= loop_time:
        print("Not enough time for another lap: sending the exit signal from the start tile.")
        exit_sent = True
        finish("back at the start with no time for another lap")

# Stop the robot, perform one final scan, print statistics and the cropped map,
# then remain in FINISHED for all later control cycles.
def finish(reason):
    global state
    set_wheels(0, 0)
    final_x, final_z, _, _ = gps_to_map()
    scan_map(final_x, final_z, heading)
    print()
    print("Finished:", reason)
    print("Straight passes completed:", passes)
    print("Steps completed in current pass:", pass_steps)
    print("Total 6 cm steps:", total_steps)
    print("Final heading:", round(heading, 2), "degrees")
    print("Scanned wall cells:", len(side_walls))
    for region in FLOORS.values():
        print(f"{region['hazard'].capitalize()} cells:", len(region["cells"]))
    reported = [t for t in seen_tokens if t["status"] == "reported"]
    print("Wall tokens reported:", len(reported), [t["type"] for t in reported])
    print("Wall tokens ignored:", sum(1 for t in seen_tokens if t["status"] != "reported"))
    print_map(final_x, final_z)
    send_map("finished: " + reason)
    state = "FINISHED"

#vision - erebus colours are flat so simple thresholds work fine
def get_frame(camera):
    device = camera["device"]
    raw = device.getImage()
    if raw is None:
        return None
    return np.frombuffer(raw, np.uint8).reshape((device.getHeight(), device.getWidth(), 4))[:, :, :3]

# 0 other 1 black 2 red 3 yellow 4 green 5 blue 6 white
def colour_classes(bgr):
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    brightest = np.maximum(np.maximum(b, g), r)
    spread = brightest - np.minimum(np.minimum(b, g), r)
    labels = np.zeros(b.shape, np.uint8)
    teal_tint = (g - r > 10) & (b - r > 10)  # wall shadow is dark but a bit teal, real black isnt
    labels[(brightest <= 60) & (spread <= 16) & ~teal_tint] = 1
    labels[(np.minimum(np.minimum(b, g), r) >= 140) & (spread <= 40)] = 6
    vivid = (brightest >= 120) & (spread >= 90)
    half = brightest // 2
    high_r, high_g, high_b = r > half, g > half, b > half
    labels[vivid & high_r & ~high_g & ~high_b] = 2
    labels[vivid & high_r & high_g & ~high_b] = 3
    labels[vivid & ~high_r & high_g & ~high_b] = 4
    labels[vivid & ~high_r & ~high_g & high_b] = 5
    return labels

#cognitive targets
def fit_circle(points):
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    (c0, c1, c2), *_ = np.linalg.lstsq(np.column_stack([x, y, np.ones_like(x)]), x * x + y * y, rcond=None)
    cx, cy = c0 / 2, c1 / 2
    return cx, cy, math.sqrt(max(c2 + cx * cx + cy * cy, 0.0))

def ring_component(labels, min_area=60):
    ring = ((labels >= 1) & (labels <= 5)).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(ring, connectivity=4)
    best = None
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        blob = components == i
        values = labels[blob]
        if not np.any((values >= 2) & (values <= 5)):
            continue
        if best is None or stats[i, cv2.CC_STAT_AREA] > best[1]:
            best = (blob, stats[i, cv2.CC_STAT_AREA])
    return None if best is None else best[0]

# pixels where the colour changes
def boundary_points(labels, blob):
    code = np.where((labels >= 1) & (labels <= 5), labels, 0).astype(np.int16)
    h, w = code.shape
    edge = np.zeros((h, w), bool)
    outer = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        neighbour = np.full((h, w), -1, np.int16)
        neighbour[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)] = code[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
        edge |= blob & (neighbour >= 0) & (neighbour != code)
        outer |= blob & (neighbour == 0)
    ys, xs = np.nonzero(edge)
    return np.column_stack([xs, ys]).astype(np.float64), outer[ys, xs]

def circle_from_3(points):
    (x1, y1), (x2, y2), (x3, y3) = points
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return cx, cy, math.hypot(x1 - cx, y1 - cy)

# ransac, every ring edge has the same centre so any edge works
def best_circle(points, max_radius, iterations=250, tolerance=1.0):
    n = len(points)
    if n < 20:
        return None
    rng = np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(iterations):
        circle = circle_from_3(points[rng.choice(n, 3, replace=False)])
        if circle is None or not 4 <= circle[2] <= max_radius:
            continue
        count = int(np.sum(np.abs(np.hypot(points[:, 0] - circle[0], points[:, 1] - circle[1]) - circle[2]) <= tolerance))
        if count > best_count:
            best, best_count = circle, count
    if best is None:
        return None
    for _ in range(2):
        inliers = np.abs(np.hypot(points[:, 0] - best[0], points[:, 1] - best[1]) - best[2]) <= 1.5 * tolerance
        if inliers.sum() < 12:
            return None
        best = fit_circle(points[inliers])
    inliers = np.abs(np.hypot(points[:, 0] - best[0], points[:, 1] - best[1]) - best[2]) <= 1.5 * tolerance
    angles = np.arctan2(points[inliers, 1] - best[1], points[inliers, 0] - best[0])
    span = np.unique(((angles + math.pi) / (2 * math.pi) * 72).astype(int) % 72).size * 5
    return best, int(inliers.sum()), span

# works even when the target is bigger then the frame, centre can be off screen
def detect_cognitive_circle(labels, expected_radius, min_band_samples=6):
    h, w = labels.shape
    blob = ring_component(labels)
    if blob is None:
        return None
    points, is_outer = boundary_points(labels, blob)
    max_radius = 3.0 * expected_radius
    found = best_circle(points, max_radius)
    if found is None:
        return None
    (cx, cy, _), inliers, span = found
    if inliers < 20 or span < 45:
        return None
    distance = np.hypot(points[:, 0] - cx, points[:, 1] - cy)
    outer_distance = distance[is_outer]
    outer_fit = (len(outer_distance) >= 12 and np.median(np.abs(outer_distance - np.median(outer_distance))) <= max(1.0, 0.04 * np.median(outer_distance)))
    if outer_fit:
        radius = float(np.median(outer_distance))  # outer edge is visible
    else:
        ys, xs = np.nonzero(blob)
        lower = float(np.percentile(np.hypot(xs - cx, ys - cy), 99)) - 1
        wall_ys, wall_xs = np.nonzero(~((labels >= 1) & (labels <= 5)))
        upper = (float(np.percentile(np.hypot(wall_xs - cx, wall_ys - cy), 1)) + 1) if len(wall_xs) else max_radius
        inner_distance = distance[~is_outer]
        if len(inner_distance) < 10 or min(upper, max_radius) <= max(lower, 4):
            return None
        best_cost, radius = None, None
        for candidate in np.arange(max(lower, 4), min(upper, max_radius), 0.25):
            error = np.min(np.abs(inner_distance[:, None] - candidate * np.arange(1, 5)[None, :] / 5), axis=1)
            cost = float(np.mean(np.minimum(error, 3.0))) + 2.0 * abs(math.log(candidate / expected_radius))
            if best_cost is None or cost < best_cost:
                best_cost, radius = cost, float(candidate)
        if radius is None:
            return None
    ring_index = np.clip(np.round(distance / (radius / 5)), 1, 5)
    if float(np.median(np.abs(distance - ring_index * radius / 5))) > max(1.0, 0.03 * radius):
        return None
    bands = []
    for band in range(5):
        votes, other = Counter(), 0
        for fraction in (0.3, 0.5, 0.7):
            sample_radius = (band + fraction) * radius / 5
            count = max(8, int(2 * math.pi * sample_radius / 1.5))
            angle = np.linspace(0, 2 * math.pi, count, endpoint=False)
            px = np.round(cx + sample_radius * np.cos(angle)).astype(int)
            py = np.round(cy + sample_radius * np.sin(angle)).astype(int)
            inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            for value in labels[py[inside], px[inside]]:
                if value in LABEL_COLOURS:
                    votes[LABEL_COLOURS[value]] += 1
                else:
                    other += 1
        total = sum(votes.values())
        bands.append(votes if total >= min_band_samples and total >= 4 * other else Counter())
    colours = {votes.most_common(1)[0][0] for votes in bands if votes}
    if len(colours) < 2:
        # A target that is one colour all over (e.g. all yellow) has no rings to find, so be strict: the whole
        # edge must be visible and the blob must really be a disc of about the expected size.
        full_disc = (len(colours) == 1 and outer_fit and span >= 270 and 0.5 * expected_radius <= radius <= 2.0 * expected_radius and 0.8 <= float(blob.sum()) / (math.pi * radius * radius) <= 1.15 and sum(1 for votes in bands if votes) >= 4)
        if not full_disc:
            return None
    return {"kind": "cognitive", "cx": cx, "cy": cy, "size": radius, "area": int(blob.sum()), "bands": bands, "outer_fit": outer_fit, "type": None}

# ring colours added up over lots of frames
# On a curved wall (or seen at an angle) the rings are an ellipse, which the circle fit rejects. Fit an
# ellipse to the coloured blob, stretch the image so it is round, detect there and map the centre back.
def detect_cognitive(labels, expected_radius, min_band_samples=6):
    found = detect_cognitive_circle(labels, expected_radius, min_band_samples)
    if found is not None:
        return found
    blob = ring_component(labels, min_area=120)
    if blob is None:
        return None
    contours, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 20:
        return None
    (ecx, ecy), (axis_w, axis_h), angle = cv2.fitEllipse(contour)
    longest, shortest = max(axis_w, axis_h), min(axis_w, axis_h)
    if shortest <= 0 or not 0.5 <= shortest / longest < 0.92:
        return None
    theta = math.radians(angle)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    stretch = np.diag([longest / axis_w, longest / axis_h])
    matrix = rot @ stretch @ rot.T
    centre = np.array([ecx, ecy])
    shift = centre - matrix @ centre
    h, w = labels.shape
    warped = cv2.warpAffine(labels, np.hstack([matrix, shift[:, None]]), (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    found = detect_cognitive_circle(warped, longest / 2 if expected_radius is None else max(expected_radius, 4), min_band_samples)
    if found is None:
        return None
    back = np.linalg.inv(matrix) @ (np.array([found["cx"], found["cy"]]) - shift)
    found["cx"], found["cy"] = float(back[0]), float(back[1])
    found["curved"] = True
    return found

def decide_rings(bands):
    rings = []
    for votes in bands:
        total = sum(votes.values())
        if total < MIN_VOTES:
            return None
        colour, count = votes.most_common(1)[0]
        if count / total < MIN_SHARE:
            return None
        rings.append(colour)
    return rings

# 'fake' if the sum is not a hazard code (an all-yellow target adds up to 0, which is a valid hazard)
def cognitive_type(bands):
    rings = decide_rings(bands)
    if rings is None:
        return None
    return HAZARDS.get(sum(RING_VALS[c] for c in rings), "fake")

def add_bands(total, bands):
    for band, votes in enumerate(bands):
        total[band] += votes

def band_summary(bands):
    return [votes.most_common(1)[0][0] if votes else "?" for votes in bands]

#victims - merges all the white bits and reads the letter inside
def find_plaque(labels, near_wall):
    h, w = labels.shape
    white = (labels == 6).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    pieces = np.zeros((h, w), np.uint8)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 4:
            continue
        if not near_wall and (area > 0.6 * w * h or (y + bh >= h and bh > 0.4 * h)):
            continue
        pieces[components == i] = 1
    if pieces.sum() < 20:
        return None
    ys, xs = np.nonzero(pieces)
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    outline = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1)
    glyph = ((outline > 0) & (labels == 1)).astype(np.uint8)
    glyph_pixels = int(glyph.sum())
    if glyph_pixels < 12 or glyph_pixels > 0.7 * outline.sum():
        return None
    gy, gx = np.nonzero(glyph)
    box = (int(gx.min()), int(gy.min()), int(gx.max() - gx.min() + 1), int(gy.max() - gy.min() + 1))
    if not 0.3 <= box[2] / box[3] <= 3.0:
        return None
    return glyph, box

# phi has 2 holes, omega has one big gap, psi has two equal ones
def classify_glyph(glyph):
    area = int(np.sum(glyph))
    if area < 12:
        return None, {}
    contours, hierarchy = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = 0
    for i, info in enumerate(hierarchy[0]):
        if info[3] >= 0:
            hole = cv2.drawContours(np.zeros_like(glyph), contours, i, 1, -1)
            if np.sum(hole & (1 - glyph)) >= max(3, 0.05 * area):
                holes += 1
    hull = cv2.convexHull(np.vstack([c.reshape(-1, 2) for c in contours]))
    hull_mask = cv2.fillConvexPoly(np.zeros_like(glyph), hull, 1)
    hull_area = max(int(np.sum(hull_mask)), 1)
    gaps = (hull_mask & (1 - glyph)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(gaps, connectivity=4)
    bays = sorted((stats[i, cv2.CC_STAT_AREA] / hull_area for i in range(1, count)), reverse=True) + [0.0, 0.0]
    big, second = bays[0], bays[1]
    features = {"holes": holes, "bay1": round(big, 2), "bay2": round(second, 2), "solid": round(area / hull_area, 2)}
    if area / hull_area > FAKE_SOLIDITY or area / hull_area < MIN_SOLIDITY:
        return None, features  # not read as a letter, so it is never reported
    omega_like = big >= 0.22 and second < 0.5 * big
    if holes >= 2:
        letter = "H"
    elif holes == 1:
        letter = "U" if omega_like else "H"
    elif omega_like:
        letter = "U"
    elif big < 0.07:
        letter = "H"
    elif second >= 0.5 * big:
        letter = "S"
    else:
        letter = "U" if big >= 0.2 else "S"
    return letter, features

# only reads it if the whole letter is in the pic
def detect_victim(labels, near_wall, min_read_side=8):
    found = find_plaque(labels, near_wall)
    if found is None:
        return None
    glyph, (x, y, bw, bh) = found
    h, w = labels.shape
    sighting = {"kind": "victim", "cx": x + bw / 2, "cy": y + bh / 2, "size": max(bw, bh), "area": int(glyph.sum()) * 3, "type": None, "features": None}
    fully_visible = x > 0 and y > 0 and x + bw < w and y + bh < h
    if fully_visible and max(bw, bh) >= min_read_side:
        sighting["type"], sighting["features"] = classify_glyph(glyph)
        solid = (sighting["features"] or {}).get("solid")
        if sighting["type"] is None and solid is not None and max(bw, bh) >= 14 and (solid < MIN_SOLIDITY or solid > FAKE_SOLIDITY):
            return None  # whole glyph in view and it is a blob or an empty outline: not a letter, so not a token (raised fakes end up here too)
    return sighting

#camera maths
def focal_length(camera):
    device = camera["device"]
    return (device.getWidth() / 2) / math.tan(device.getFov() / 2)

def expected_target_radius(camera, wall):
    if not math.isfinite(wall):
        wall = MAX_WALL
    return focal_length(camera) * TARGET_R / max(wall - camera["lens_offset"], 0.008)

# best thing this camera can see right now
def look(camera, kind=None):
    frame = get_frame(camera)
    if frame is None:
        return None
    labels = colour_classes(frame)
    candidates = []
    wall = side_wall_distance(camera)
    if not math.isfinite(wall) or wall > MAX_WALL:
        # nothing close straight out of the side: the token may be on a wall off to one side of that
        # (half wall at a U-turn), so use the nearest wall within 30 degrees either way for the size/shape checks
        shift = resolution // 12
        near = [sector_distance((camera["ray"] + sign * shift) % resolution, width=shift // 2) for sign in (1, -1)]
        near = [d for d in near if math.isfinite(d) and d <= MAX_WALL]
        if near:
            wall = min(near)
    if kind in (None, "cognitive"):
        sighting = detect_cognitive(labels, expected_target_radius(camera, wall))
        if sighting and sighting["outer_fit"] and math.isfinite(wall) and wall < MAX_WALL:
            measured = wall - focal_length(camera) * TARGET_R / sighting["size"]
            if 0.0 <= measured <= 0.05:
                # whole edge visible so we can tell where the lens is
                camera["lens_offset"] += 0.2 * (measured - camera["lens_offset"])
        candidates.append(sighting)
    if kind in (None, "victim"):
        candidates.append(detect_victim(labels, near_wall=math.isfinite(wall) and wall < 0.08))
    candidates = [c for c in candidates if c is not None]
    return max(candidates, key=lambda c: c["area"]) if candidates else None

def describe(sighting):
    if sighting is None:
        return "nothing"
    text = (f"{sighting['kind']} {'radius' if sighting['kind'] == 'cognitive' else 'size'}={sighting['size']:.1f}px " f"centre=({sighting['cx']:.0f},{sighting['cy']:.0f}) type={sighting['type']}")
    if sighting["kind"] == "cognitive":
        text += f" visible rings={band_summary(sighting['bands'])}"
    if sighting["kind"] == "victim" and sighting["features"]:
        text += f" shape={sighting['features']}"
    return text

#token bookkeeping
def image_error(camera, sighting):
    return sighting["cx"] - camera["device"].getWidth() / 2

# rough world position, just so we dont do the same one twice
def estimate_token_position(camera, wall_distance, error_px):
    camera_to_wall = max(wall_distance - camera["lens_offset"], 0.005)
    ahead = camera["creep_sign"] * error_px / focal_length(camera) * camera_to_wall
    angle = math.radians(get_absolute_imu_heading())
    forward_x, forward_z = -math.sin(angle), -math.cos(angle)
    right_x, right_z = math.cos(angle), -math.sin(angle)
    position = gps.getValues()
    # x, z of the token plus the direction the camera is looking (so the two faces of a thin wall are different tokens)
    return (position[0] + forward_x * ahead + camera["side"] * right_x * wall_distance, position[2] + forward_z * ahead + camera["side"] * right_z * wall_distance, camera["side"] * right_x, camera["side"] * right_z)

# same token = same kind, same wall face and close together
def find_known_token(position, kind=None):
    for entry in seen_tokens:
        if kind is not None and entry["kind"] != kind:
            continue
        if entry["nx"] * position[2] + entry["nz"] * position[3] <= 0:
            continue
        if math.hypot(entry["x"] - position[0], entry["z"] - position[1]) < SAME_TOKEN_DIST:
            return entry
    return None

def token_is_handled(position, kind=None):
    entry = find_known_token(position, kind)
    return entry is not None and (entry["status"] in ("reported", "ignored") or entry["attempts"] >= MAX_TRIES)

def remember_token(position, status, token_type=None, kind=None):
    entry = find_known_token(position, kind)
    if entry is None:
        entry = {"x": position[0], "z": position[1], "nx": position[2], "nz": position[3], "kind": kind, "status": status, "attempts": 0, "type": None}
        seen_tokens.append(entry)
    entry["status"] = status
    entry["type"] = token_type or entry["type"]
    if status == "failed":
        entry["attempts"] += 1

# remember the token under both the spot where it was first seen and the spot measured later,
# so the same sighting is recognised (and its failed attempts counted) next time
def remember_current(status, token_type=None):
    remember_token(tok["seen_position"], status, token_type, tok["kind"])
    if tok["position"] != tok["seen_position"]:
        remember_token(tok["position"], status, token_type, tok["kind"])

# saves both cameras to the pics folder
def save_frames():
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), PIC_FOLDER)
    os.makedirs(folder, exist_ok=True)
    for camera in cams:
        frame = get_frame(camera)
        if frame is not None:
            path = os.path.join(folder, f"step_{total_steps:03d}_{camera['name']}.png")
            cv2.imwrite(path, frame)
    print("Camera frames saved to", folder)

def print_vision_summary():
    print("VISION CHECK after step", total_steps)
    if SAVE_PICS:
        save_frames()
    for camera in cams:
        sighting = look(camera)
        wall = side_wall_distance(camera)
        note = ""
        if sighting is not None:
            if not math.isfinite(wall) or wall > MAX_WALL:
                note = " | wall too far, ignored"
            elif token_is_handled(estimate_token_position(camera, wall, image_error(camera, sighting)), sighting["kind"]):
                note = " | already handled"
        print(f"  {camera['name']:14s} | wall {wall:.3f} m | {describe(sighting)}{note}")

#token states
def learn_creep_direction(camera, image_shift):
    if abs(image_shift) < 0.5:
        return
    camera["creep_sign"] = -1 if image_shift > 0 else 1
    camera["calibrated"] = True
    print(f"Calibration: {camera['name']} creep direction {camera['creep_sign']:+d} " f"(token moved {image_shift:+.1f} px while driving forward)")

# starts on the first new token either camera sees
def look_for_new_token(resume_state):
    for camera in cams:
        sighting = look(camera)
        previous, camera["track"] = camera.get("track"), None
        track_bands = camera.get("track_bands")
        camera["track_bands"] = None
        if sighting is None:
            continue
        wall = wall_toward_token(camera, image_error(camera, sighting))
        far = False
        if sighting["kind"] == "cognitive":
            # how far away the target looks from its size. If that is much further than the wall the lidar sees beside
            # the robot, the target is on a wall behind or past something (a stub wall, the far side of a gap): do not
            # ignore it, go to it (the wall distance is then taken from its size instead of the lidar).
            implied = focal_length(camera) * TARGET_R / sighting["size"] + camera["lens_offset"]
            if not math.isfinite(wall) or wall > MAX_WALL or implied > MAX_WALL + 0.05:
                if sighting["size"] < FAR_MIN_RADIUS or implied > FAR_MAX_DIST:
                    continue
                far = True
                wall = implied
        elif not math.isfinite(wall) or wall > MAX_WALL:
            continue
        position = estimate_token_position(camera, wall, image_error(camera, sighting))
        if token_is_handled(position, sighting["kind"]):
            continue
        if sighting["kind"] == "cognitive":
            if track_bands is None or previous is None:
                track_bands = [Counter() for _ in range(5)]
            add_bands(track_bands, sighting["bands"])
            camera["track_bands"] = track_bands
        if resume_state == "MOVE":
            camera["track"] = (sighting["cx"], average_encoder())
            if not camera["calibrated"]:
                if previous is None or average_encoder() - previous[1] < 0.03:
                    continue
                learn_creep_direction(camera, sighting["cx"] - previous[0])
            if abs(image_error(camera, sighting)) > TRIGGER_PX:
                continue
        begin_token(camera, sighting, position, resume_state, track_bands, far, wall)
        camera["track"] = camera["track_bands"] = None
        return True
    return False

def begin_token(camera, sighting, position, resume_state, track_bands=None, far=False, dist=None):
    global state, tok
    set_wheels(0, 0)
    bands = [Counter() for _ in range(5)]
    if sighting["kind"] == "cognitive":
        add_bands(bands, track_bands or sighting["bands"])
    tok = {"bands": bands, "scanned": False, "scan_targets": [], "after_scan": "", "read_type": None, "camera": camera, "kind": sighting["kind"], "position": position, "seen_position": position, "resume_state": resume_state, "move_progress": ((left_encoder.getValue() - start_l) + (right_encoder.getValue() - start_r)) / 2, "pause_encoder": average_encoder(), "base_heading": cardinal(heading), "align_start": average_encoder(), "segment_direction": None, "segment_start": 0.0, "segment_error": 0.0, "lost_frames": 0, "last_drive": 0, "recover_drive": 0, "settle": 0, "approached": False, "approach_start": 0.0, "approach_distance": 0.0, "align_votes": Counter(), "votes": Counter(), "report_start": 0.0, "hold": 0, "off_px": 0.0, "depth_samples": {}, "depth_sigmas": [], "depth_frames": 0,}
    tok["first_err"] = image_error(camera, sighting)
    tok["align_t0"] = robot.getTime()
    tok["far"] = far
    tok["dist"] = dist
    print()
    print("========================================")
    print("NEW WALL TOKEN SEEN" + (" (far: " + format(dist, ".2f") + " m away by its size)" if far else ""))
    print("Camera:", camera["name"])
    print("Sighting:", describe(sighting))
    print("Side wall distance:", round(side_wall_distance(camera), 4), "m")
    print("Image offset:", round(image_error(camera, sighting), 1), "px")
    print("Paused navigation state:", resume_state)
    if sighting["kind"] == "cognitive":
        print("Rings seen so far:", band_summary(bands), "| votes:", [sum(v.values()) for v in bands])
    print("========================================")
    state = "TOKEN_ALIGN"

# only the tip of the token is in view: turn 45 degrees towards it and read it from there
def start_tip_look(error):
    global state
    camera = tok["camera"]
    direction = camera["creep_sign"] * (1 if error > 0 else -1)
    tok.update(tipped=True, peeked=True, peek_dir=direction, peek_moved=False, approached=False, wall_before=None)
    print(f"Only the tip of the token is in view ({error:.1f} px off centre): turning {PEEK_ANGLE} degrees to look at it.")
    state = "TOKEN_PEEK_TURN"

# looking at 45 degrees (U-turn): a token seen here is read from this angle, then the robot turns in and reports it
def look_for_angled_token(resume_state, base):
    global state
    for camera in cams:
        sighting = look(camera)
        if sighting is None:
            continue
        error = image_error(camera, sighting)
        r = wall_toward_token(camera, error)
        if not math.isfinite(r):
            continue
        axis = heading + camera["turn"]
        d = r * math.cos(math.radians(angle_error(axis, cardinal(axis))))
        if d > MAX_WALL + 0.06:
            continue
        position = estimate_token_position(camera, d, error)
        if token_is_handled(position, sighting["kind"]):
            continue
        begin_token(camera, sighting, position, resume_state, None, False, d)
        tok.update(base_heading=base, tipped=True, peeked=True, peek_moved=False, peek_dir=1, report_start=robot.getTime(), wall_before=None)
        print(f"Token seen from the {PEEK_ANGLE} degree look in {camera['name']}: reading it from here.")
        state = "TOKEN_PEEK_READ"
        return True
    return False

# give up (can retry once)
def abort_token(reason):
    set_wheels(0, 0)
    remember_current("failed")
    print()
    print("TOKEN ABORTED:", reason)
    end_token()

def end_token():
    global state
    if tok["approached"] and tok["approach_distance"] > 0:
        state = "TOKEN_RETURN_TURN_IN"
    else:
        resume_navigation()

# goes back to driving, counts any creeping as part of the step
def resume_navigation():
    global state, tok, wait_steps, start_l, start_r
    set_wheels(0, 0)
    state = tok["resume_state"]
    if state == "MOVE":
        net = average_encoder() - tok["pause_encoder"]
        progress = max(0.0, tok["move_progress"] + net)
        start_l = left_encoder.getValue() - progress
        start_r = right_encoder.getValue() - progress
    elif state == "AFTER_STEP":
        wait_steps = 0
    print("Resuming navigation state:", state)
    tok = None

# slow move along the wall, returns a reason if its not safe
def creep(direction, speed):
    if abs(average_encoder() - tok["align_start"]) > ALIGN_MAX:
        return "token could not be centred within the travel limit"
    if direction > 0 and (blocked_floor_detected() or get_front_lidar() < STOP_DIST):
        return "blocked ahead while aligning"
    if direction < 0 and get_back_lidar() < STOP_DIST:
        return "blocked behind while aligning"
    tok["last_drive"] = direction
    if direction > 0:
        drive_straight(speed, tok["base_heading"])
    else:
        set_wheels(-speed, -speed)
    return None

# sends robot gps in cm + the letter
def send_report(token_type):
    if emitter is None:
        print("REPORT FAILED: emitter device is unavailable")
        return False
    position = gps.getValues()
    x_cm, z_cm = round(position[0] * 100), round(position[2] * 100)
    emitter.send(struct.pack("i i c", x_cm, z_cm, token_type.encode("utf-8")))
    global last_report_time, last_report_text
    last_report_time = robot.getTime()
    last_report_text = f"{token_type} at ({x_cm}, {z_cm}) cm"
    print()
    print("========================================")
    print("SUPERVISOR REPORT SENT")
    print("Kind:", tok["kind"], "| Code:", token_type)
    print("Camera:", tok["camera"]["name"])
    print("Robot GPS cm:", (x_cm, z_cm))
    print("Side wall distance:", round(side_wall_distance(tok["camera"]), 4), "m")
    print_reading()
    print("========================================")
    return True

def collect_reading(sighting):
    if sighting is None:
        return
    if sighting["kind"] == "cognitive":
        add_bands(tok["bands"], sighting["bands"])
    elif sighting["type"]:
        tok["votes"][sighting["type"]] += 1

def current_type():
    if tok["kind"] == "cognitive":
        return cognitive_type(tok["bands"])
    votes = tok["votes"] + tok["align_votes"]
    return votes.most_common(1)[0][0] if votes else None

def print_reading():
    if tok["kind"] == "cognitive":
        print("Rings:", band_summary(tok["bands"]), "| votes per ring:", [sum(v.values()) for v in tok["bands"]], "| reading:", current_type())
    else:
        print("Letter votes:", dict(tok["votes"] + tok["align_votes"]), "| reading:", current_type())

# creeps a bit each way to see more rings
def start_scan(after):
    global state
    here = average_encoder()
    sign = tok["camera"]["creep_sign"]
    tok.update(scanned=True, scan_start=None, after_scan=after, scan_targets=[here + SCAN_MOVE * sign, here - SCAN_MOVE * sign, here])
    print("Reading unclear: scanning along the wall to see more of the token.")
    state = "TOKEN_SCAN"

# 3D (fake) letter victims: the rules say a fake victim has the same letter but raised off the wall, and that
# a sensor can see the depth. For each lidar layer the wall either side of the plaque is fitted with a straight
# line; any ray on the plaque that is nearer than that line is something sticking out of the wall.
def depth_frame(centre):
    data = get_range_image()
    layers = len(data) // resolution
    step = 2 * math.pi / resolution
    readings, sigmas = [], []
    for layer in range(layers):
        window, left, right = [], [], []
        for offset in range(-60, 61):
            r = data[layer * resolution + (centre + offset) % resolution]
            if not math.isfinite(r):
                continue
            x, y = r * math.sin(offset * step), r * math.cos(offset * step)
            if abs(x) <= PLAQUE_HALF:
                window.append((offset, x, y))
            elif abs(x) <= PLAQUE_HALF + BASE_BAND:
                (left if x < 0 else right).append((x, y))
        if len(left) < 4 or len(right) < 4 or not window:
            continue
        base = left + right
        n = len(base)
        sx, sy = sum(x for x, _ in base), sum(y for _, y in base)
        sxx, sxy = sum(x * x for x, _ in base), sum(x * y for x, y in base)
        denom = n * sxx - sx * sx
        if abs(denom) < 1e-12:
            continue
        slope = (n * sxy - sx * sy) / denom
        intercept = (sy - slope * sx) / n
        sigma = math.sqrt(sum((y - intercept - slope * x) ** 2 for x, y in base) / n)
        if sigma > FLAT_SIGMA:
            continue  # not a flat wall here (corner, gap...), so say nothing
        sigmas.append(sigma)
        for offset, x, y in window:
            readings.append((layer, offset, intercept + slope * x - y))
    return readings, sigmas

def add_depth_sample(centre):
    readings, sigmas = depth_frame(centre)
    if not readings:
        return
    tok["depth_frames"] += 1
    tok["depth_sigmas"].extend(sigmas)
    for layer, offset, depth in readings:
        tok["depth_samples"].setdefault((layer, offset), []).append(depth)

# (fake, depth, noise, readings): fake is True / False, or None if the wall was not flat enough to tell.
# Each ray's depth is the median over time (this removes lidar noise), then the two deepest rays are averaged.
def token_is_3d():
    by_layer = {}
    for (layer, offset), values in tok["depth_samples"].items():
        if len(values) >= DEPTH_FRAMES:
            by_layer.setdefault(layer, []).append(sorted(values)[len(values) // 2])
    if not by_layer:
        return None, 0.0, 0.0, tok["depth_frames"]
    depth = max(sum(sorted(medians, reverse=True)[:2]) / min(2, len(medians)) for medians in by_layer.values())
    sigmas = sorted(tok["depth_sigmas"])
    return depth >= FAKE_DEPTH, depth, sigmas[len(sigmas) // 2], tok["depth_frames"]

# Size check for fake (3D) victims. A raised letter is closer to the camera, so it looks bigger than a flat one on the same
# wall. The pixel size depends on how far away the camera is, so it is turned into a width in mm using the wall distance
# from the lidar: a flat letter always gives about the same width, a raised one gives a bigger number.
# It only rejects once FAKE_LETTER_MM is set; until then it just prints the numbers (use them to pick the limit).
def is_fake_victim(camera, sighting=None):
    fresh = look(camera, "victim")  # always a fresh look: the old sighting can be from a different moment or camera
    sighting = fresh if fresh is not None else (sighting if sighting is not None and sighting.get("kind") == "victim" else None)
    if sighting is None:
        return False
    wall_distance = side_wall_distance(camera)
    if not math.isfinite(wall_distance):
        return False
    width_mm = sighting["size"] * (wall_distance + camera["lens_offset"]) / focal_length(camera) * 1000
    print(f"Size check: wall distance {wall_distance:.4f} m | letter {sighting['size']:.1f} px | looks {width_mm:.1f} mm wide"
          + ("" if FAKE_LETTER_MM is None else f" | limit {FAKE_LETTER_MM} mm"))
    return FAKE_LETTER_MM is not None and width_mm > FAKE_LETTER_MM

# True if this letter victim is a 3D fake: it is then ignored and never reported
def reject_if_fake(where):
    fake, depth, noise, frames = token_is_3d()
    verdict = "cannot tell (wall not flat or too few readings)" if fake is None else ("FAKE, sticks out of the wall" if fake else "flat, real")
    print(f"3D check ({where}): sticks out {depth * 1000:.1f} mm | wall noise {noise * 1000:.2f} mm | {frames} frames -> {verdict}")
    if fake:
        print("Fake (3D) victim: not reported.")
        remember_current("ignored", "fake3d")
        end_token()
        return True
    return False

# gives back the letter to send or deals with fake/unclear ones
def resolve_reading(after):
    reading = current_type()
    print_reading()
    if reading is None:
        if not tok["scanned"]:
            start_scan(after)
        else:
            abort_token("token could not be read")
        return None
    if reading in ("fake", "flat"):
        print("Not a valid hazard (" + reading + "): not reported.")
        remember_current("ignored", reading)
        end_token()
        return None
    if tok["kind"] == "victim" and reject_if_fake("lidar"):
        return None
    return reading

def send_and_hold(code):
    global state
    if send_report(code):
        remember_current("reported", code)
        tok["hold"] = HOLD_STEPS
        state = "TOKEN_HOLD"
    else:
        abort_token("report could not be sent")

def finish_report():
    print()
    print("REPORT WINDOW COMPLETE | kind:", tok["kind"])
    code = resolve_reading("TOKEN_MEASURE")
    if code:
        send_and_hold(code)
#main loop
print("Hazard-aware left-boundary wall-following controller started. [token controller v4]")
print("Camera FOV (rad):", round(camera1.getFov(), 3), round(camera2.getFov(), 3))
while robot.step(timestep) != -1:
    cycle_id += 1
    if start_heading is not None:
        heading = get_relative_heading()
    read_supervisor()
    back_to_start()
    # time is nearly up: send what has been mapped so far and stop
    if start_heading is not None and not map_sent and time_nearly_up():
        set_wheels(0, 0)
        print()
        print(f"{MAP_SEND_BEFORE_END:.0f} s of game time left (supervisor: game {game_time_left}, real {real_time_left}): sending the map.")
        send_map("time nearly up")
        state = "FINISHED"
    # first scan
    if state == "WAIT":
        set_wheels(0, 0)
        if not imu_is_ready():
            continue
        wait_steps -= 1
        if wait_steps <= 0:
            start_heading = get_absolute_imu_heading()
            heading = 0.0
            sim_start_time = robot.getTime()
            position = gps.getValues()
            start_gps = (position[0], position[2])
            print("Absolute starting IMU heading:", round(start_heading, 2), "degrees")
            print("Initial left wall distance:", round(get_left_lidar(), 4), "m")
            print("Initial right wall distance:", round(get_right_lidar(), 4), "m")
            scan_map(START_X, START_Z, heading, mark_scanned=True)
            print("Initial scan complete. Beginning first straight pass.")
            pass_steps = 0
            start_new_step()
    # drive one step
    elif state == "MOVE":
        average_change = (abs(left_encoder.getValue() - start_l) + abs(right_encoder.getValue() - start_r)) / 2
        rgb = read_colour()
        floor = classify_floor(*rgb)
        if floor is not None:
            record_floor(floor)
        if floor is not None and not FLOORS[floor]["blocked"]:
            cell = gps_to_map()[:2]
            if cell not in FLOORS[floor]["cells"]:
                FLOORS[floor]["cells"].add(cell)
                if in_map(*cell) and grid[cell[1]][cell[0]] != "#":
                    grid[cell[1]][cell[0]] = FLOORS[floor]["symbol"]
                    known[cell[1], cell[0]] = True
                if len(FLOORS[floor]["cells"]) % 25 == 1:
                    print()
                    print(f"{FLOORS[floor]['log']} DETECTED | RGB:", rgb, "| map position:", cell)
        elif floor is not None:
            set_wheels(0, 0)
            map_x, map_z, _, _ = gps_to_map()
            mark_floor_region(map_x, map_z, heading, floor)
            print()
            print(f"{FLOORS[floor]['log']} DETECTED | RGB:", rgb)
            begin_floor_avoidance(average_change, FLOORS[floor]["hazard"])
            continue
        front_clearance = get_front_lidar()
        if front_clearance < STOP_DIST:
            set_wheels(0, 0)
            if travelling:
                # a planned step that ends right at a wall: count it as done instead of abandoning the route
                slow_steps = max(0, slow_steps - 1)
                pass_steps += 1
                total_steps += 1
                wait_steps = 8
                state = "AFTER_STEP"
                continue
            print()
            print("Front wall reached. Front clearance:", round(front_clearance, 4), "m")
            state = "END_PASS"
            continue
        if average_change >= STEP_ENC:
            set_wheels(0, 0)
            if step_start_gps is not None:
                now_gps = gps.getValues()
                moved = math.hypot(now_gps[0] - step_start_gps[0], now_gps[2] - step_start_gps[2])
                if moved < STUCK_MOVE:
                    begin_unstick(f"a 6 cm step moved the robot only {moved * 100:.1f} cm")
                    continue
            slow_steps = max(0, slow_steps - 1)
            pass_steps += 1
            total_steps += 1
            wait_steps = 8
            state = "AFTER_STEP"
            continue
        if look_for_new_token("MOVE"):
            continue
        map_x, map_z, _, _ = gps_to_map()
        scan_map(map_x, map_z, heading, mark_scanned=True)
        drive_straight(TURN_EXIT_SPEED if slow_steps > 0 else SPEED, target_heading)
    # stopped after a step, decide where to go
    elif state == "AFTER_STEP":
        set_wheels(0, 0)
        wait_steps -= 1
        if wait_steps > 0:
            continue
        if last_summary != total_steps:
            last_summary = total_steps
            print_vision_summary()
        if look_for_new_token("AFTER_STEP"):
            continue
        map_x, map_z, _, _ = gps_to_map()
        scan_map(map_x, map_z, heading)
        front_clearance = get_front_lidar()
        left_clearance = get_left_turn_clearance()
        print("Total Step", total_steps, "| Current pass step", pass_steps, "complete. Front clearance:", round(front_clearance, 4), "m")
        if total_steps >= MAX_STEPS:
            finish("temporary total-step limit reached")
            continue
        if check_return_home():
            if state == "FINISHED":
                continue
        # phase 1 = one wall-following lap (GPS says when we are home), phase 2 = visit every spot beside a wall
        if travelling:
            if follow_route():
                continue
            print("Route finished.")
            if route_mode == "home" and current_node() == (0, 0):
                finish("everything reachable has been visited and the robot is back at the start")
                continue
            # The cameras look sideways, so a token on a wall straight ahead (the end of a half wall, the far wall of a
            # U-turn) is invisible. If the route ended facing a wall with none beside us, turn so it is on a camera's side.
            if route_mode != "home" and front_clearance < MAX_WALL and min(get_left_lidar(), get_right_lidar()) > MAX_WALL:
                turn = 90 if get_left_turn_clearance() >= get_right_lidar() else -90
                print("Wall straight ahead at the end of the route: turning so a side camera can look at it.")
                passes += 1
                pass_steps = 0
                start_turn(turn)
                continue
        else:
            here_node = current_node()
            stall_steps = 0 if here_node not in visited else stall_steps + 1
            visited.add(here_node)
            key = (here_node, int(cardinal(heading)))
            step_states[key] += 1
            if not lap_done:
                now = gps.getValues()
                away = math.hypot(now[0] - start_gps[0], now[2] - start_gps[1])
                lap_away = max(lap_away, away)
                if lap_away >= LAP_AWAY and away <= LAP_HOME:
                    lap_done = True
                    print("LAP COMPLETE: back at the start (GPS", round(away, 3), "m away). Now checking floating walls.")
                elif stall_steps >= STALL_STEPS:
                    lap_done = True
                    print("No new ground for", stall_steps, "steps: ending the lap early. Now checking floating walls.")
                elif step_states[key] >= REVISIT_LIMIT:
                    lap_done = True
                    print("Same spot and heading again before reaching the start: ending the lap early. Now checking floating walls.")
                elif total_steps >= LAP_MAX_STEPS:
                    lap_done = True
                    print("Lap step limit reached. Now checking floating walls.")
        if lap_done and not travelling and not dodging_hole and total_steps >= next_plan_step:
            if start_exploring():
                continue
        if dodging_hole:
            detour_steps += 1
            print("Black-hole detour step:", detour_steps, "of at least", MIN_STEPS_LEFT)
            if detour_steps < MIN_STEPS_LEFT:
                print("Continuing straight to clear the black hole.")
                start_new_step()
                continue
            left_has_hole = direction_has_blocked_floor(90)
            print("Left route contains known black hole:", left_has_hole)
            if left_clearance >= SIDE_CLEAR and not left_has_hole:
                print("Safe left opening found after clearing the black hole.")
                dodging_hole = False
                detour_steps = 0
                passes += 1
                pass_steps = 0
                start_turn(90)
                continue
            if front_clearance >= FRONT_CLEAR and not direction_has_blocked_floor(0):
                print("Left is not safe yet. Continuing detour forward.")
                start_new_step()
                continue
            print("Cannot continue detour forward.")
            state = "END_PASS"
            continue
        action = choose_boundary_direction()
        if action is None:
            finish("no safe boundary direction")
        elif action == 0:
            start_new_step()
        else:
            passes += 1
            pass_steps = 0
            start_turn(action)
    # back off a hole or passage
    elif state == "REVERSE":
        reversed_by = (abs(left_encoder.getValue() - rev_l) + abs(right_encoder.getValue() - rev_r)) / 2
        if reversed_by < rev_target:
            set_wheels(-BACK_SPEED, -BACK_SPEED)
            continue
        set_wheels(0, 0)
        map_x, map_z, _, _ = gps_to_map()
        scan_map(map_x, map_z, heading)
        print("Reverse from", last_hazard, "complete.")
        if turn_after is not None:
            saved_turn, turn_after = turn_after, None
            print("Turning right to avoid", last_hazard, ".")
            passes += 1
            pass_steps = 0
            start_turn(saved_turn)
        else:
            state = "END_PASS"
    # end of a straight bit
    elif state == "END_PASS":
        set_wheels(0, 0)
        if travelling:
            unreachable.add(route_goal)
            travelling = False
            route.clear()
        passes += 1
        map_x, map_z, _, _ = gps_to_map()
        scan_map(map_x, map_z, heading)
        print()
        print("Straight pass", passes, "complete.")
        action = choose_boundary_direction()
        if action is None:
            finish("no safe direction after straight pass")
        elif action == 0:
            print("Forward remains safe. Continuing straight.")
            pass_steps = 0
            start_new_step()
        else:
            pass_steps = 0
            if uturn_pending and get_front_lidar() < UTURN_STANDOFF - 0.004 and get_back_lidar() > STOP_DIST + 0.03:
                # dead end: the end wall is too close for a side camera to see all of it. Back off first.
                uturn_action = action
                uturn_start = gps.getValues()
                print(f"Dead end ({get_front_lidar():.3f} m ahead): backing off to {UTURN_STANDOFF:.3f} m so the end wall can be checked for tokens.")
                state = "UTURN_BACKOFF"
            else:
                start_turn(action)
    elif state == "UTURN_BACKOFF":
        pos = gps.getValues()
        backed = math.hypot(pos[0] - uturn_start[0], pos[2] - uturn_start[2])
        if get_front_lidar() < UTURN_STANDOFF and backed < UTURN_BACK_MAX and get_back_lidar() > STOP_DIST + 0.015:
            set_wheels(-BACK_SPEED / 2, -BACK_SPEED / 2)
            continue
        set_wheels(0, 0)
        print(f"Backed off {backed * 100:.1f} cm (end wall {get_front_lidar():.3f} m ahead). Turning round.")
        start_turn(uturn_action)
    elif state == "UNSTICK_BACK":
        pos = gps.getValues()
        backed = math.hypot(pos[0] - unstick_start[0], pos[2] - unstick_start[2])
        if backed < unstick_dist and robot.getTime() - unstick_time < UNSTICK_TIME and get_back_lidar() > STOP_DIST:
            set_wheels(-BACK_SPEED, -BACK_SPEED)
            continue
        set_wheels(0, 0)
        # take the most open way that is not straight ahead and not into known hazard floor
        options = []
        for name, clearance, turn in (("Left", get_left_turn_clearance(), 90), ("Right", get_right_lidar(), -90), ("Back", get_back_lidar(), 180)):
            if not direction_has_blocked_floor(turn):
                options.append((clearance, turn, name))
        options.sort(reverse=True)
        choice = options[0] if options else (0.0, 180, "Back")
        if stuck_streak >= 3:
            choice = next((o for o in options if o[2] == "Back"), choice)
        print(f"Backed off {backed * 100:.1f} cm. Turning {choice[2].lower()} (clearance {choice[0]:.3f} m) to try another way.")
        uturn_pending = False
        passes += 1
        pass_steps = 0
        start_turn(choice[1])
    elif state == "TURN":
        # a turn that is far from its target and not getting closer is also a jam
        turn_error = abs(angle_error(target_heading, heading))
        if turn_watch is None:
            turn_watch = (robot.getTime(), turn_error)
        elif robot.getTime() - turn_watch[0] >= TURN_WATCH_TIME:
            if turn_error > 10 and turn_watch[1] - turn_error < 2.0:
                begin_unstick("a turn is not getting any closer to its target")
                continue
            turn_watch = (robot.getTime(), turn_error)
        # first 90 of a 180 is slow, then we stop for longer so the cameras can look
        if turn_toward(target_heading, UTURN_SPEED if uturn_pending else None):
            wait_steps = UTURN_WAIT if uturn_pending else 10
            state = "AFTER_TURN"
    elif state == "AFTER_TURN":
        set_wheels(0, 0)
        wait_steps -= 1
        if wait_steps > 0:
            continue
        # after every turn: look for tokens on the new walls before driving off
        # (for a 180 this is also the halfway check before the second 90)
        if uturn_pending:
            print("Halfway through a 180: checking both cameras for tokens.")
            print_vision_summary()
            uturn_angle_pending = UTURN_ANGLE_LOOK
        uturn_pending = False
        if look_for_new_token("AFTER_TURN"):
            continue
        if uturn_angle_pending:
            uturn_angle_pending = False
            uturn_base = cardinal(heading)
            uturn_angles = [-PEEK_ANGLE, PEEK_ANGLE]
            print(f"Looking {PEEK_ANGLE} degrees to both sides before finishing the U-turn.")
            state = "UTURN_ANGLE_TURN"
            continue
        slow_steps = TURN_EXIT_STEPS
        map_x, map_z, _, _ = gps_to_map()
        scan_map(map_x, map_z, heading)
        if travelling:
            if follow_route():
                continue
            print("Route finished. Back to wall following.")
        front_clearance = get_front_lidar()
        print()
        print("Turn complete. New heading:", round(heading, 2))
        print("New front clearance:", round(front_clearance, 4), "m")
        # just turned right so the hole is beside us
        if dodging_hole and detour_steps == 0:
            if front_clearance < FRONT_CLEAR:
                print("Forced-right detour direction is physically blocked.")
                state = "END_PASS"
            else:
                print("Beginning forced-right black-hole detour.")
                pass_steps = 0
                start_new_step()
        else:
            front_has_hole = direction_has_blocked_floor(0)
            if front_clearance < FRONT_CLEAR or front_has_hole:
                print("New direction leads into known black floor." if front_has_hole else "New direction does not have enough clearance.")
                state = "END_PASS"
            else:
                print("Beginning next straight section.")
                pass_steps = 0
                start_new_step()
    elif state == "UTURN_ANGLE_TURN":
        if turn_toward(normalize_heading(uturn_base + uturn_angles[0])):
            set_wheels(0, 0)
            wait_steps = 8
            state = "UTURN_ANGLE_WAIT"
    elif state == "UTURN_ANGLE_WAIT":
        set_wheels(0, 0)
        wait_steps -= 1
        if wait_steps > 0:
            continue
        print(f"U-turn look at {uturn_angles[0]:+d} degrees.")
        state = "UTURN_ANGLE_AFTER"
        if look_for_angled_token("UTURN_ANGLE_AFTER", uturn_base):
            continue
    elif state == "UTURN_ANGLE_AFTER":
        set_wheels(0, 0)
        if uturn_angles:
            uturn_angles.pop(0)
        state = "UTURN_ANGLE_TURN" if uturn_angles else "UTURN_ANGLE_BACK"
    elif state == "UTURN_ANGLE_BACK":
        if turn_toward(uturn_base):
            set_wheels(0, 0)
            wait_steps = 4
            state = "AFTER_TURN"
    # get the token in the middle of the camera
    elif state == "TOKEN_ALIGN":
        camera = tok["camera"]
        if robot.getTime() - tok["align_t0"] > ALIGN_TIMEOUT:
            abort_token("could not get the token centred in time")
            continue
        sighting = look(camera, tok["kind"])
        if sighting is None:
            tok["lost_frames"] += 1
            if not camera["calibrated"] and tok["last_drive"]:
                # pushed it out of view so we went the wrong way
                camera["creep_sign"] *= -1
                camera["calibrated"] = True
                tok["recover_drive"] = -tok["last_drive"]
                print(f"Calibration: token lost, {camera['name']} creep direction flipped " f"to {camera['creep_sign']:+d}; creeping back to find it")
            if tok["recover_drive"] and tok["lost_frames"] < 4 * LOST_FRAMES:
                problem = creep(tok["recover_drive"], CREEP_MIN * 2)
                if problem:
                    abort_token(problem)
                continue
            set_wheels(0, 0)
            if tok["lost_frames"] >= LOST_FRAMES:
                if not tok.get("tipped") and abs(tok.get("last_error", 0.0)) >= TIP_ERR_PX:
                    start_tip_look(tok["last_error"])
                else:
                    abort_token("token lost from view while aligning")
            continue
        tok["lost_frames"] = 0
        tok["recover_drive"] = 0
        error = image_error(camera, sighting)
        tok["last_error"] = error
        if sighting["kind"] == "cognitive":
            add_bands(tok["bands"], sighting["bands"])
        elif sighting["type"] and abs(error) <= 2 * ALIGN_TOL:
            tok["align_votes"][sighting["type"]] += 1
        if abs(error) <= ALIGN_TOL:
            set_wheels(0, 0)
            tok["settle"] = SETTLE
            print(f"Token centred in {camera['name']} (offset {error:.1f} px): {describe(sighting)}")
            state = "TOKEN_MEASURE"
            continue
        direction = camera["creep_sign"] * (1 if error > 0 else -1)
        if direction != tok["segment_direction"]:
            tok.update(segment_direction=direction, segment_start=average_encoder(), segment_error=abs(error))
        if not camera["calibrated"] and abs(average_encoder() - tok["segment_start"]) >= CALIB_MOVE:
            if abs(error) > tok["segment_error"] + 1:
                camera["creep_sign"] *= -1
                camera["calibrated"] = True
                tok["segment_direction"] = None
                set_wheels(0, 0)
                print(f"Calibration: {camera['name']} creep direction flipped to {camera['creep_sign']:+d}")
                continue
            if abs(error) < tok["segment_error"] - 1:
                camera["calibrated"] = True
                print(f"Calibration: {camera['name']} creep direction confirmed ({camera['creep_sign']:+d})")
        speed = max(CREEP_MIN, min(CREEP_MAX, ALIGN_KP * abs(error)))
        problem = creep(direction, speed)
        if problem:
            # e.g. a victim on a half wall beside a perpendicular wall: we cannot get level with it, so read it from where we are
            if abs(error) <= OFFCENTRE_FRAC * camera["device"].getWidth():
                set_wheels(0, 0)
                tok["off_px"] = error
                tok["settle"] = SETTLE
                print(f"Cannot centre ({problem}). Reading from here, {error:.1f} px off centre: {describe(sighting)}")
                state = "TOKEN_MEASURE"
            elif not tok.get("tipped") and abs(error) >= TIP_ERR_PX:
                set_wheels(0, 0)
                print(f"Cannot centre ({problem}).")
                start_tip_look(error)
            else:
                abort_token(problem)
    # close enough to report?
    elif state == "TOKEN_MEASURE":
        set_wheels(0, 0)
        tok["settle"] -= 1
        if tok["settle"] > 0:
            continue
        camera = tok["camera"]
        wall = wall_toward_token(camera, tok["off_px"])
        if tok.get("far"):
            wall = tok["dist"]  # the lidar beside the robot sees the nearer wall that is in the way
        tok["position"] = estimate_token_position(camera, wall, tok["off_px"])
        print("Side wall distance at token:", round(wall, 4), "m (report limit", REPORT_DIST, "m)" + (" [from its size]" if tok.get("far") else ""))
        if tok["kind"] == "victim" and is_fake_victim(camera, sighting if "sighting" in globals() else None):
            remember_current("ignored", "fake")
            print("Fake victim detected.")
            end_token()
            continue
        if wall <= REPORT_DIST:
            tok["report_start"] = robot.getTime()
            print(f"Holding still for {STOP_TIME} s and reading the token.")
            state = "TOKEN_REPORT"
        elif wall <= MAX_WALL or tok.get("far"):
            tok["report_start"] = robot.getTime()
            tok["wall_before"] = wall
            print("Too far from the wall to report here: reading the token before driving in.")
            state = "TOKEN_READ"
        else:
            abort_token("wall too far to report")
    # read it before driving closer
    elif state == "TOKEN_READ":
        set_wheels(0, 0)
        if tok["kind"] == "victim":
            add_depth_sample(tok["camera"]["ray"])
        collect_reading(look(tok["camera"], tok["kind"]))
        if robot.getTime() - tok["report_start"] >= READ_TIME:
            code = resolve_reading("TOKEN_MEASURE")
            if code:
                tok["read_type"] = code
                print("Token read as", code, "- turning in to report from closer.")
                state = "TOKEN_TURN_IN"
    elif state == "TOKEN_SCAN":
        collect_reading(look(tok["camera"], tok["kind"]))
        goal = tok["scan_targets"][0]
        offset = goal - average_encoder()
        if tok.get("scan_start") is None:
            tok["scan_start"] = robot.getTime()
        scan_done = False
        if abs(offset) < 0.05:
            set_wheels(0, 0)
            tok["scan_targets"].pop(0)
            scan_done = not tok["scan_targets"]
        elif robot.getTime() - tok["scan_start"] > SCAN_TIMEOUT:
            print("Scan took too long: reading from here.")
            scan_done = True
        else:
            direction = 1 if offset > 0 else -1
            # the scan only goes a short way either side of where it started, so the travel limit of the aligning does not apply
            # (it used to make the scan jam when the robot was already near that limit)
            blocked = (direction > 0 and (blocked_floor_detected() or get_front_lidar() < STOP_DIST)) or (direction < 0 and get_back_lidar() < STOP_DIST)
            if blocked:
                set_wheels(0, 0)
                if len(tok["scan_targets"]) > 1:
                    # a wall is in the way: skip the rest of the sweep and go back to where the scan started
                    tok["scan_targets"] = [tok["scan_targets"][-1]]
                else:
                    # the way back is blocked as well (wall in front): just read from here
                    print("Wall in the way of the scan: reading from here.")
                    scan_done = True
            else:
                tok["last_drive"] = direction
                if direction > 0:
                    drive_straight(CREEP_MIN * 2, tok["base_heading"])
                else:
                    set_wheels(-CREEP_MIN * 2, -CREEP_MIN * 2)
        if scan_done:
            set_wheels(0, 0)
            if not tok["scan_targets"] or len(tok["scan_targets"]) >= 1:
                print("Scan complete.")
            tok["settle"] = SETTLE
            tok["scan_start"] = None
            state = tok["after_scan"]
    # wall too far so turn and drive to it
    elif state == "TOKEN_TURN_IN":
        if turn_toward(normalize_heading(tok["base_heading"] + tok["camera"]["turn"])):
            tok["approach_start"] = average_encoder()
            expected = tok.get("wall_before")
            front = get_front_lidar()
            if not tok.get("peeked") and expected is not None and front < expected - PEEK_BLOCK:
                # A nearer wall is straight ahead (the token is on a wall behind it or round its end): driving in would just
                # run into that wall. Go a little along the wall, then look at the token at an angle.
                tok["peeked"] = True
                tok["approached"] = False
                print(f"Something is in the way ({front:.3f} m ahead, the token is about {expected:.3f} m away): going along the wall and looking at it at an angle.")
                state = "TOKEN_PEEK_TURNBACK"
            else:
                tok["approached"] = True
                state = "TOKEN_DRIVE_IN"
    elif state == "TOKEN_PEEK_TURNBACK":
        if turn_toward(tok["base_heading"]):
            err = tok.get("first_err", 0.0)
            tok["peek_dir"] = 1 if abs(err) < 1 else (1 if tok["camera"]["creep_sign"] * err > 0 else -1)
            tok["peek_start"] = average_encoder()
            state = "TOKEN_PEEK_STEP"
    elif state == "TOKEN_PEEK_STEP":
        direction = tok["peek_dir"]
        moved = (average_encoder() - tok["peek_start"]) * direction
        blocked = (direction > 0 and (get_front_lidar() < STOP_DIST + 0.01 or blocked_floor_detected())) or (direction < 0 and get_back_lidar() < STOP_DIST + 0.01)
        if moved >= PEEK_STEP or blocked:
            set_wheels(0, 0)
            print("Moved", round(moved, 2), "rad along the wall" + (" (blocked)" if blocked else "") + ": turning to look at the token at an angle.")
            tok["peek_moved"] = True
            state = "TOKEN_PEEK_TURN"
        elif direction > 0:
            drive_straight(APPROACH_SPD, tok["base_heading"])
        else:
            set_wheels(-APPROACH_SPD, -APPROACH_SPD)
    elif state == "TOKEN_PEEK_TURN":
        # turning away from the wall makes the side camera look forward along it, towards the wall makes it look back
        sign = 1 if tok["camera"]["turn"] > 0 else -1
        angle = -tok["peek_dir"] * sign * PEEK_ANGLE
        if turn_toward(normalize_heading(tok["base_heading"] + angle)):
            tok["report_start"] = robot.getTime()
            state = "TOKEN_PEEK_READ"
    elif state == "TOKEN_PEEK_READ":
        set_wheels(0, 0)
        collect_reading(look(tok["camera"], tok["kind"]))
        if robot.getTime() - tok["report_start"] >= STOP_TIME:
            print_reading()
            code = current_type()
            if code in ("fake", "flat"):
                print("Not a valid hazard (" + code + "): not reported.")
                remember_current("ignored", code)
                tok["peek_failed"] = "invalid"
            elif code:
                tok["read_type"] = code
            elif not tok.get("read_type"):
                tok["peek_failed"] = "unreadable"
            if not tok.get("peek_failed"):
                tok["wall_before"] = None
                print("Identified from the angled view as", tok["read_type"], "- turning in to report.")
            state = "TOKEN_PEEK_BACK"
    elif state == "TOKEN_PEEK_BACK":
        if tok.get("peek_failed") or not tok.get("read_type"):
            # back along the wall to where it started so navigation carries on from the right place
            if turn_toward(tok["base_heading"]):
                if not tok.get("peek_moved", True):
                    # looked from where we stood: nothing to undo
                    set_wheels(0, 0)
                    if tok.get("peek_failed") == "invalid":
                        end_token()
                    else:
                        abort_token("could not identify the token from the angled view")
                    continue
                tok["peek_dir"] = -tok["peek_dir"]
                tok["peek_start"] = average_encoder()
                state = "TOKEN_PEEK_UNDO"
        else:
            state = "TOKEN_TURN_IN"
    elif state == "TOKEN_PEEK_UNDO":
        direction = tok["peek_dir"]
        moved = (average_encoder() - tok["peek_start"]) * direction
        if moved >= PEEK_STEP:
            set_wheels(0, 0)
            if tok.get("peek_failed") == "invalid":
                end_token()
            else:
                abort_token("could not identify the token from the angled view")
        elif direction > 0:
            drive_straight(APPROACH_SPD, tok["base_heading"])
        else:
            set_wheels(-APPROACH_SPD, -APPROACH_SPD)
    elif state == "TOKEN_DRIVE_IN":
        travelled = abs(average_encoder() - tok["approach_start"])
        front_clearance = get_front_lidar()
        stop_reason = None
        if blocked_floor_detected():
            stop_reason = "blocked floor ahead"
        elif front_clearance <= APPROACH_DIST:
            stop_reason = f"wall reached ({front_clearance:.3f} m)"
        elif travelled >= (max(APPROACH_MAX, (tok["dist"] - APPROACH_DIST + 0.03) / WHEEL_M) if tok.get("far") and tok.get("dist") else APPROACH_MAX):
            stop_reason = "approach travel limit"
        if stop_reason:
            set_wheels(0, 0)
            tok["approach_distance"] = travelled
            print("Approach stopped:", stop_reason, "| encoder distance:", round(travelled, 3))
            if front_clearance <= REPORT_DIST:
                tok["depth_samples"], tok["depth_sigmas"], tok["depth_frames"] = {}, [], 0  # now measuring with the front rays
                tok["report_start"] = robot.getTime()
                print(f"Facing the token {front_clearance:.3f} m away: holding still for {STOP_TIME} s.")
                state = "TOKEN_REPORT_FACING"
            else:
                abort_token("could not get close enough to the wall")
        else:
            drive_straight(APPROACH_SPD, normalize_heading(tok["base_heading"] + tok["camera"]["turn"]))
    # it was centred before turning so its right in front
    elif state == "TOKEN_REPORT_FACING":
        set_wheels(0, 0)
        if tok["kind"] == "victim":
            add_depth_sample(0)
        if robot.getTime() - tok["report_start"] >= STOP_TIME:
            if tok["kind"] == "victim" and reject_if_fake("facing"):
                continue
            send_and_hold(tok["read_type"])
    # stay still, read and send
    elif state == "TOKEN_REPORT":
        set_wheels(0, 0)
        if tok["kind"] == "victim":
            add_depth_sample(tok["camera"]["ray"])
        sighting = look(tok["camera"], tok["kind"])
        if sighting and (sighting["kind"] == "cognitive" or abs(image_error(tok["camera"], sighting)) <= max(2 * ALIGN_TOL, abs(tok["off_px"]) + ALIGN_TOL)):
            collect_reading(sighting)
        if robot.getTime() - tok["report_start"] >= STOP_TIME:
            finish_report()
    elif state == "TOKEN_HOLD":
        set_wheels(0, 0)
        tok["hold"] -= 1
        if tok["hold"] <= 0:
            end_token()
    # drive back out after going in
    elif state == "TOKEN_RETURN_TURN_IN":
        if turn_toward(normalize_heading(tok["base_heading"] + tok["camera"]["turn"])):
            tok["approach_start"] = average_encoder()
            state = "TOKEN_DRIVE_OUT"
    elif state == "TOKEN_DRIVE_OUT":
        if abs(average_encoder() - tok["approach_start"]) < tok["approach_distance"]:
            set_wheels(-APPROACH_SPD, -APPROACH_SPD)
        else:
            set_wheels(0, 0)
            state = "TOKEN_RETURN_TURN_BACK"
    elif state == "TOKEN_RETURN_TURN_BACK":
        if turn_toward(tok["base_heading"]):
            resume_navigation()
    elif state == "FINISHED":
        set_wheels(0, 0)
set_wheels(0, 0)