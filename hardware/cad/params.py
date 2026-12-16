"""
SCUTTLE crab robot - single source of truth for every dimension.

Edit values here (or put overrides in params_overrides.yaml next to this file)
and re-run `build_all.py`; every part, the assembly, the checks and the gait
analysis are regenerated from these numbers.

Units: millimetres, grams, degrees (unless a name says otherwise).

Frames
------
Body frame B : X forward, Y left, Z up, origin on the ground under the body
               centre when the robot stands at its nominal height.
Pod frame  P : origin on the hip-yaw axis at the yaw-servo case bottom plane;
               x radially outward, z up, y = z cross x.  Every leg pod is
               built once in P and placed six times (rotated copies, no
               mirrored parts).
Lift frame L : origin on the lift (knee-less 2-DOF "femur") axis, axes
               parallel to P.

Confidence tags used in `SOURCES`
---------------------------------
  DOC   official drawing / datasheet value
  DOC2  value given identically by >= 2 independent vendor listings
  MEAS  measured by us from a 1:1 official drawing (pixel measurement)
  EST   engineering estimate - MEASURE THE REAL PART and update
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, asdict

# --------------------------------------------------------------------------
# Purchased components (envelopes)
# --------------------------------------------------------------------------


@dataclass
class ServoMG90S:
    L: float = 22.8          # case length                      DOC2
    W: float = 12.2          # case width (12.4 in one listing)  DOC2
    H_tab: float = 18.5      # case bottom -> underside of tabs  DOC2 ('F')
    t_tab: float = 2.5       # tab thickness                     EST
    L_tabs: float = 32.1     # tab tip to tab tip                DOC2 ('E')
    H_cover: float = 24.5    # top of rectangular cover (conservative) EST
    H_boss: float = 28.4     # top of round gear boss            DOC2 ('C')
    H_total: float = 32.5    # top of output spline              DOC2 ('A')
    e_shaft: float = 6.1     # shaft axis -> nearest end face    EST
    boss_d: float = 11.8     # round gear boss diameter          EST
    spline_d: float = 4.8    # output spline OD                  EST
    hole_pitch: float = 27.8 # tab hole spacing (slotted +-0.6)  EST
    hole_d: float = 2.0      # tab hole                          EST
    cable_exit_z: float = 4.0  # cable centre above case bottom, far end  EST
    mass: float = 13.4       # g                                 DOC
    stall_kgcm_4v8: float = 1.8   # kgf.cm                       DOC
    stall_kgcm_6v0: float = 2.2   # kgf.cm                       DOC
    speed_4v8: float = 0.10  # s / 60 deg                        DOC
    speed_6v0: float = 0.08  # s / 60 deg                        DOC
    stall_current: float = 0.70  # A                             DOC
    travel_deg: float = 180.0    # usable with 500-2500 us pulses EST


@dataclass
class Horn:
    """Single-arm horn that ships with the MG90S."""
    hub_d: float = 7.2       # EST
    hub_h: float = 1.9       # hub height below the arm          EST
    arm_t: float = 1.8       # EST
    arm_len: float = 17.5    # axis -> tip                        EST
    w_root: float = 6.4      # EST
    w_tip: float = 4.0       # EST
    hole_r: tuple = (10.0, 14.0)  # screw holes used (radius from axis) EST
    gap_above_boss: float = 0.5   # hub bottom above gear boss   EST


@dataclass
class Bearing623:
    d: float = 3.0           # ISO 623-2Z                         DOC
    D: float = 10.0
    B: float = 4.0
    mass: float = 1.6        # g                                  DOC2


@dataclass
class Pi5:
    L: float = 85.0          # DOC (RPi 5 mechanical drawing)
    W: float = 56.0          # DOC
    hole_dx: float = 58.0    # DOC
    hole_dy: float = 49.0    # DOC
    hole_inset: float = 3.5  # DOC
    hole_d: float = 2.7      # DOC
    pcb_t: float = 1.5       # MEAS
    top_h: float = 16.5      # tallest part (RJ45) above PCB top  MEAS
    bottom_h: float = 2.0    # parts below PCB                    MEAS
    port_overhang: float = 3.0  # USB/RJ45 overhang past board edge DOC
    cooler_L: float = 63.5   # Active Cooler footprint            DOC
    cooler_W: float = 42.5   # DOC
    cooler_h: float = 13.7   # DOC
    mass: float = 46.0       # g  (board)                          EST
    cooler_mass: float = 29.0  # g                                 DOC2


@dataclass
class CameraOV9281:
    """Arducam 'mini' OV9281 (Pi camera V1/V2 board size)."""
    bw: float = 25.0         # board width (along hole pitch 21)   DOC (V2 drawing)
    bh: float = 23.862       # board height                        DOC
    hole_dx: float = 21.0    # DOC (V2 drawing)
    hole_dy: float = 12.5    # DOC
    hole_inset: float = 2.0  # DOC
    hole_d: float = 2.2      # DOC
    lens_cx: float = 12.5    # lens centre from left edge          EST
    lens_cy: float = 14.4    # lens centre from hole-row edge      DOC (V2: 23.862-9.462)
    pcb_t: float = 1.0       # EST
    holder: float = 14.0     # square lens-holder base             EST
    holder_h: float = 6.0    # EST
    lens_d: float = 14.0     # lens barrel OD (M12 class)          EST
    lens_h: float = 12.0     # lens protrusion above holder        EST
    back_h: float = 4.0      # FPC connector + parts on back       EST
    mass: float = 6.0        # g with lens                         EST


@dataclass
class ToFVL53:
    """Pololu VL53L0X/L1X/L3CX/L4CD carrier (items 2490/3415/3416/3692)."""
    w: float = 12.7          # DOC
    h: float = 17.8          # DOC
    t: float = 1.2           # DOC
    hole_d: float = 2.2      # DOC
    hole_edge: float = 2.5   # holes 2.5 from right edge and top/bottom  DOC
    sensor_x: float = 6.9    # sensor centre from left edge         DOC
    sensor_y: float = 8.9    # sensor centre from bottom            DOC
    fov_deg: float = 27.0    # VL53L1X full FoV                      DOC (ST)
    header_h: float = 8.5    # right-angle header + wires behind     EST
    mass: float = 0.5


@dataclass
class OLED13:
    """1.3in 128x64 SH1106 I2C module (generic 4-pin)."""
    w: float = 35.4          # DOC2 (Baolaiya, Pololu SPI version)
    h: float = 33.5          # DOC2
    t_total: float = 4.2     # PCB+glass+FPC                         EST
    view_w: float = 31.42    # viewing area                          EST
    view_h: float = 16.7     # EST
    view_cy: float = 18.5    # view centre from PCB bottom (pins on top) EST
    pins_h: float = 9.0      # header + plug behind PCB              EST
    mass: float = 6.0        # EST


@dataclass
class PCA9685:
    L: float = 62.5          # DOC (Adafruit 815)
    W: float = 25.4          # DOC
    t: float = 1.6
    parts_h: float = 3.0     # DOC (3 mm without headers)
    header_h: float = 12.0   # servo header + plugs                  EST
    mass: float = 9.0        # with headers                          DOC2/EST


@dataclass
class Battery2S:
    L: float = 105.0         # typical 2S 2200 mAh LiPo               EST
    W: float = 35.0
    H: float = 20.0
    mass: float = 120.0      # EST


@dataclass
class ServoBEC:
    """6 V >= 8 A UBEC for the 12 servos (separate from the Pi supply)."""
    L: float = 50.0
    W: float = 28.0
    H: float = 13.0
    mass: float = 25.0       # EST


@dataclass
class PiBuck:
    """5.1 V / 5 A buck for the Pi (e.g. Pololu D36V50F5, 40.6x30.5)."""
    L: float = 40.6          # DOC (1.6 x 1.2 in)
    W: float = 30.5
    H: float = 12.0          # EST
    mass: float = 10.0       # EST


@dataclass
class Connector2x3:
    """Blind-mate 2x3 0.1in Dupont housing (pod <-> body)."""
    w: float = 7.6
    h: float = 5.1
    L: float = 14.0
    mate: float = 6.0        # pin engagement


@dataclass
class Inserts:
    m3_long_d: float = 4.0   # hole for M3x5.7 OD4.6 heat-set insert
    m3_long_L: float = 5.7
    m3_short_d: float = 4.0  # hole for M3x4 OD4.6 short insert
    m3_short_L: float = 4.0
    m25_d: float = 3.2       # hole for M2.5x4 insert
    m25_L: float = 4.0
    od_m3: float = 4.6


# --------------------------------------------------------------------------
# Design parameters
# --------------------------------------------------------------------------


@dataclass
class Fit:
    servo: float = 0.30      # per side, servo pockets
    tab: float = 0.40        # tab ledge length margin
    bearing_d: float = 10.15 # pocket for 10.00 bearing (PETG prints ~0.1 small)
    lip_hole: float = 7.0
    m3_clear: float = 3.4
    m2_clear: float = 2.4
    m2_pilot: float = 1.7    # self-tapping M2 into PETG
    m25_pilot: float = 2.2
    board: float = 0.35      # per side, PCB pockets
    rot_gap: float = 0.5     # axial gap between rotating faces


@dataclass
class Pod:
    # yaw (hip) joint ---------------------------------------------------
    yaw_wall: float = 2.4
    yaw_floor: float = 5.0          # coxa floor under yaw servo (holds insert)
    ledge_extra: float = 1.0        # tab ledge beyond tab tips
    # lift (femur) joint ------------------------------------------------
    c: float = 34.0                 # yaw axis -> lift axis (radial); >= yaw ledge + lift tab
    yaw_block_out: float = 11.4     # outer end of yaw-servo block (tab tip 10.75 + margin)
    z_L: float = 8.0                # lift axis height in P
    lift_wall: float = 2.4
    back_plate: float = 5.0         # coxa plate behind lift servo (insert)
    tab_post_y: float = 7.2         # thickness of lift tab posts (screw grip)
    # C-bracket (static, bolts to the body) ----------------------------
    web_x_in: float = -28.5         # inner face of bracket web
    web_t: float = 5.0
    width: float = 30.0             # bracket width (y)
    arm_t: float = 5.0
    upper_arm_r: float = 15.0       # rounded end radius around yaw axis
    lower_arm_r: float = 15.0       # = width/2: full-width stadium end. A narrower end makes the arm
                                    # underside a ~65 deg overhang in print orientation (on its side)
    ear_top: float = 8.0            # ear height above upper arm
    ear_bot: float = 8.0            # ear height below lower arm
    ear_bolt_y: float = 8.5
    conn_z: float = 25.0            # blind-mate connector height in P (clears yaw tabs)
    gusset: float = 4.5
    # leg (rigid femur+tibia, lift frame L coordinates (x, z)) ---------
    knee: tuple = (22.0, 4.0)
    knee_bolt_off: tuple = (2.5, 5.5)   # +- offset of the two knee bolts
    foot: tuple = (13.0, -64.0)         # sole contact point at neutral
    femur_t: float = 5.0
    femur_hub_r: float = 10.0
    femur_knee_r: float = 7.0
    knee_boss_d: float = 10.0
    tibia_t: float = 8.0
    tibia_w_top: float = 15.0
    tibia_w_bot: float = 10.0
    cap_wall: float = 1.6
    cap_sole: float = 2.5
    cap_len: float = 16.0
    # joint ranges (deg) -------------------------------------------------
    yaw_min: float = -70.0
    yaw_max: float = 70.0
    lift_min: float = -25.0         # negative = foot pushed down/in
    lift_max: float = 70.0          # 70 = parked (foot near hip height)


@dataclass
class Body:
    L: float = 150.0                # octagon length (X)
    W: float = 125.0                # octagon width (Y)
    facet: float = 38.0             # corner facet length (>= bracket width + 8)
    wall: float = 2.0
    floor: float = 2.0
    lid_t: float = 2.4
    lid_lip: float = 3.0
    socket_boss_d: float = 10.0
    socket_boss_t: float = 5.0      # insert boss depth inside the wall
    socket_recess: float = 0.8      # locating recess for the bracket web
    deck_t: float = 2.5
    deck_gap: float = 2.0           # battery top -> deck underside
    pi_standoff: float = 5.0
    post_d: float = 10.0
    batt_x0: float = -62.0          # battery rear end X (nominal; slides on velcro for COM trim)
    batt_bay: tuple = (-72.6, 50.0) # usable battery bay X range
    ubec_xy: tuple = (-45.0, 22.0)  # min corner of servo UBEC
    buck_xy: tuple = (-45.5, -51.5) # min corner of Pi buck
    pi_x0: float = -69.0            # Pi board rear edge X (ports face rear)
    pca_x0: float = 24.0            # PCA9685 rear edge X
    vent_slot: float = 3.0
    socket_margin: float = 2.0      # tub extends this far beyond the bracket web (insert edge distance)
    col_r: float = 5.0              # socket insert columns (vertical ribs behind each pod socket)
    col_depth: float = 5.4          # column axis depth behind the octagon face
    sleeve_len: float = 10.0        # connector sleeve length inside the wall
    lid_boss_xy: tuple = (69.1, 26.0)
    deck_post_front: tuple = (45.0, 40.0)
    deck_post_rear: tuple = (-62.0, 27.0)
    deck_x: tuple = (-64.0, 64.0)
    door_screw_y: float = 24.0
    switch_z: float = 95.0
    # sensors / face
    oled_z0: float = 62.0           # OLED PCB bottom Z
    tof_z: float = 47.0             # ToF sensor centre height
    tof_side_y: float = 24.0
    tof_side_yaw: float = 35.0      # side sensors yawed outwards
    tof_centre_pitch: float = 25.0  # centre sensor pitched down (step/cliff)
    # stereo eye bar on the lid
    cam_baseline: float = 70.0
    cam_pitch_down: float = 10.0
    eyebar_x: float = 58.0          # camera PCB front face X (at lens height)
    eyebar_h: float = 22.0          # lens axis height above the lid top
    eyebar_t: float = 5.0           # camera plate thickness
    eyebar_foot_t: float = 4.0


@dataclass
class Material:
    name: str = "PETG"
    density: float = 1.27           # g/cm3 (ABS: 1.04)
    perimeters: int = 3
    line_w: float = 0.42
    top_bottom: float = 0.8         # mm solid skin
    infill: float = 0.30            # gyroid, structural parts
    tpu_density: float = 1.21


@dataclass
class Printer:
    name: str = "Snapmaker U1"
    bed_x: float = 270.0            # DOC (Snapmaker spec page)
    bed_y: float = 270.0
    bed_z: float = 270.0
    nozzle: float = 0.4


@dataclass
class Params:
    servo: ServoMG90S = field(default_factory=ServoMG90S)
    horn: Horn = field(default_factory=Horn)
    bearing: Bearing623 = field(default_factory=Bearing623)
    pi: Pi5 = field(default_factory=Pi5)
    cam: CameraOV9281 = field(default_factory=CameraOV9281)
    tof: ToFVL53 = field(default_factory=ToFVL53)
    oled: OLED13 = field(default_factory=OLED13)
    pca: PCA9685 = field(default_factory=PCA9685)
    batt: Battery2S = field(default_factory=Battery2S)
    ubec: ServoBEC = field(default_factory=ServoBEC)
    buck: PiBuck = field(default_factory=PiBuck)
    conn: Connector2x3 = field(default_factory=Connector2x3)
    ins: Inserts = field(default_factory=Inserts)
    fit: Fit = field(default_factory=Fit)
    pod: Pod = field(default_factory=Pod)
    body: Body = field(default_factory=Body)
    mat: Material = field(default_factory=Material)
    printer: Printer = field(default_factory=Printer)

    # ---------------------------------------------------------------- derived
    @property
    def lift_y_b(self) -> float:
        """Lift-servo case bottom position along P-y, chosen so the two femur
        plates sit symmetric about y = 0 (foot in the radial plane)."""
        s, h, f, p = self.servo, self.horn, self.fit, self.pod
        # horn side: plate inner face = horn top - recess (arm_t)
        # (horn top = servo top + small)
        horn_top = s.H_total + 0.1
        plate_in_h = horn_top - h.arm_t            # relative to y_b
        plate_out_h = plate_in_h + p.femur_t
        # pivot side: back plate, rotating gap, plate
        plate_in_p = -(f.rot_gap + p.back_plate + f.rot_gap)  # relative to y_b
        plate_out_p = plate_in_p - p.femur_t
        mid = 0.5 * (plate_out_h + plate_out_p)
        return -mid

    @property
    def femur_y(self):
        """(inner, outer) y faces of horn-side and pivot-side femur plates."""
        s, h, f, p = self.servo, self.horn, self.fit, self.pod
        yb = self.lift_y_b
        horn_top = yb + s.H_total + 0.1
        h_in = horn_top - h.arm_t
        h_out = h_in + p.femur_t
        p_in = yb - (f.rot_gap + p.back_plate + f.rot_gap)
        p_out = p_in - p.femur_t
        return (h_in, h_out), (p_in, p_out)

    @property
    def yaw_shaft_top(self) -> float:
        return self.servo.H_total

    @property
    def upper_arm_z(self):
        z0 = self.servo.H_total + 0.1       # horn top touches arm underside
        return z0, z0 + self.pod.arm_t

    @property
    def lower_arm_z(self):
        top = -self.pod.yaw_floor - self.fit.rot_gap
        return top - self.pod.arm_t, top

    @property
    def leg_r(self) -> float:
        fx, fz = self.pod.foot
        return math.hypot(fx, fz)

    @property
    def leg_psi0(self) -> float:
        """Angle of the foot below horizontal, seen from the lift axis (deg)."""
        fx, fz = self.pod.foot
        return math.degrees(math.atan2(-fz, fx))

    @property
    def H_L(self) -> float:
        """Lift-axis height above ground at nominal stance."""
        return -self.pod.foot[1]

    @property
    def Z0(self) -> float:
        """Height of the pod frame origin (yaw servo case bottom) in B."""
        return self.H_L - self.pod.z_L

    @property
    def web_z(self):
        lo, _ = self.lower_arm_z
        _, hi = self.upper_arm_z
        return lo - self.pod.ear_bot, hi + self.pod.ear_top

    @property
    def tub_z(self):
        """(bottom, top) of the body tub in B - spans the pod sockets."""
        lo, hi = self.web_z
        m = self.body.socket_margin
        return self.Z0 + lo - m, self.Z0 + hi + m

    @property
    def floor_top(self) -> float:
        return self.tub_z[0] + self.body.floor

    @property
    def deck_z(self):
        z0 = self.floor_top + self.batt.H + self.body.deck_gap
        return z0, z0 + self.body.deck_t

    @property
    def lid_z(self):
        return self.tub_z[1], self.tub_z[1] + self.body.lid_t

    @property
    def pi_z(self) -> float:
        """Pi PCB bottom Z."""
        return self.deck_z[1] + self.body.pi_standoff

    # ------------------------------------------------------------- legs
    LEGS = ("LF", "LM", "LR", "RF", "RM", "RR")

    def socket(self, leg: str):
        """Socket face centre (x, y), outward unit normal angle (deg)."""
        b = self.body
        hx, hy = b.L / 2, b.W / 2
        d = b.facet / math.sqrt(2)
        side = 1 if leg[0] == "L" else -1
        if leg[1] == "M":
            return (0.0, side * hy), 90.0 * side
        if leg[1] == "F":
            cx, cy, ang = hx - d / 2, hy - d / 2, 45.0
        else:
            cx, cy, ang = -(hx - d / 2), hy - d / 2, 135.0
        return (cx, side * cy), ang * side

    @property
    def socket_to_yaw(self) -> float:
        """Octagon face -> yaw axis distance (web sits in a shallow recess)."""
        return -(self.pod.web_x_in - self.pod.web_t) - self.body.socket_recess

    def yaw_axis(self, leg: str):
        (cx, cy), ang = self.socket(leg)
        r = self.socket_to_yaw
        a = math.radians(ang)
        return (cx + r * math.cos(a), cy + r * math.sin(a)), ang

    def to_dict(self):
        return asdict(self)


def load(overrides: str | None = None) -> Params:
    """Default parameters, optionally patched by a YAML file
    {section: {name: value}}."""
    P = Params()
    path = overrides or os.path.join(os.path.dirname(__file__), "params_overrides.yaml")
    if os.path.exists(path):
        import yaml
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        for sec, vals in data.items():
            obj = getattr(P, sec)
            for k, v in (vals or {}).items():
                if not hasattr(obj, k):
                    raise KeyError(f"unknown parameter {sec}.{k}")
                cur = getattr(obj, k)
                setattr(obj, k, tuple(v) if isinstance(cur, tuple) else v)
    return P


SOURCES = {
    "MG90S body 22.8x12.2x28.5": "servodatabase.com/servo/towerpro/mg90s; getfpv.com (DOC2)",
    "MG90S A-F 32.5/22.8/28.4/12.4/32.1/18.5": "hobbycomponents.com 835; wiltronics.com.au (DOC2)",
    "MG90S torque/speed/current/mass": "AZ-Delivery MG90S Datenblatt (DOC)",
    "Raspberry Pi 5 outline/holes": "datasheets.raspberrypi.com/rpi5/raspberry-pi-5-mechanical-drawing.pdf (DOC)",
    "Raspberry Pi 5 heights": "pixel-measured from the 1:1 side view of the same drawing (MEAS)",
    "Active Cooler 63.5x42.5x13.7": "Raspberry Pi Ltd drawing 'Active Cooler for Raspberry Pi 5' (DOC)",
    "OV9281 mini board 25x24, V1/V2 size": "arducam.com mini-ov9281 product page; waveshare OV9281-120 (25x23.86)",
    "Pi camera V2 hole pattern": "datasheets.raspberrypi.com/camera/camera-module-2-mechanical-drawing.pdf (DOC)",
    "VL53 carrier 12.7x17.8, holes": "pololu.com/file/0J1194/vl53l0x-carrier-dimension-diagram.pdf (DOC)",
    "OLED 1.3in 35.4x33.5": "Baolaiya SH1106 I2C listing; Pololu 1.3in OLED dims (DOC2)",
    "PCA9685 62.5x25.4x3": "adafruit.com/product/815 (DOC)",
    "Snapmaker U1 270x270x270": "snapmaker.com/snapmaker-u1/specs; Snapmaker Orca U1 profile (DOC)",
    "623-2Z 3x10x4": "ISO 15 / standard deep-groove bearing (DOC)",
}
