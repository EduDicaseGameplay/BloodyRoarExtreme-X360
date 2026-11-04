// Xbox 360 controllers as original Xbox controllers. The 360 pad has the same layout: its shoulder buttons stand in
// for the original's black (RB) and white (LB) buttons, which the game reads as analog, so a press reads 255.
#include "core/input.h"

#include "host.h"

namespace input {

void Init() {}

Pad Poll(int port) {
    Pad p;
    XINPUT_STATE s;
    if (port < 0 || port > 3 || XInputGetState(DWORD(port), &s) != ERROR_SUCCESS) return p;
    const XINPUT_GAMEPAD& g = s.Gamepad;
    p.connected = true;
    // original order: up down left right start back left thumb right thumb, the same bits as XINPUT_GAMEPAD
    p.buttons = uint16_t(g.wButtons & 0x00FF);
    p.analog[0] = (g.wButtons & XINPUT_GAMEPAD_A) ? 255 : 0;
    p.analog[1] = (g.wButtons & XINPUT_GAMEPAD_B) ? 255 : 0;
    p.analog[2] = (g.wButtons & XINPUT_GAMEPAD_X) ? 255 : 0;
    p.analog[3] = (g.wButtons & XINPUT_GAMEPAD_Y) ? 255 : 0;
    p.analog[4] = (g.wButtons & XINPUT_GAMEPAD_RIGHT_SHOULDER) ? 255 : 0;  // black
    p.analog[5] = (g.wButtons & XINPUT_GAMEPAD_LEFT_SHOULDER) ? 255 : 0;   // white
    p.analog[6] = g.bLeftTrigger;
    p.analog[7] = g.bRightTrigger;
    p.lx = g.sThumbLX;
    p.ly = g.sThumbLY;
    p.rx = g.sThumbRX;
    p.ry = g.sThumbRY;
    return p;
}

void Rumble(int port, uint16_t left, uint16_t right) {
    if (port < 0 || port > 3) return;
    XINPUT_VIBRATION v;
    v.wLeftMotorSpeed = left;
    v.wRightMotorSpeed = right;
    XInputSetState(DWORD(port), &v);
}

}  // namespace input
