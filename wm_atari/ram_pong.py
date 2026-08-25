"""Ground-truth ball/paddle y-coordinates read directly from ALE RAM, for reward shaping.

Byte offsets (49=ball_x, 54=ball_y, 51=our paddle's y) were verified empirically against this
exact ale-py/Stella build (see .build-tools/probe_ram*.py-style checks run during development),
not just taken from a published table: byte 51 is static under NOOP and moves oppositely under
RIGHT/LEFT, and bytes 49/54 move by a constant step every frame while the ball is in flight and
read exactly 0 on both before serve / between points -- which is the "ball not in play" sentinel
used below.
"""

BALL_X_BYTE = 49
BALL_Y_BYTE = 54
PLAYER_Y_BYTE = 51


def read_ram_state(ale):
    """ale: the ale_py.ALEInterface from env.unwrapped.ale. Returns (ball_x, ball_y, player_y)
    as plain ints; ball_x == ball_y == 0 means the ball isn't currently in play."""
    ram = ale.getRAM()
    return int(ram[BALL_X_BYTE]), int(ram[BALL_Y_BYTE]), int(ram[PLAYER_Y_BYTE])
