/*
 * xsr_host.dll: the PC side of the runtime that is shared with the other recompilers.
 *
 * It is port_gfx (Vulkan presentation with FSR 1.0 and DLSS) and port_input (every controller SDL3 knows) from
 * port-installer, built into one DLL the core loads at run time, plus what this console needs on top:
 *   - a keyboard and mouse read as one more Xbox pad (console titles only know a pad);
 *   - one call that gives the core the player's pad, whatever it came from.
 *   - the sound output chosen in the launcher, for the core's XAudio2 and WASAPI hooks, and an ASIO interface.
 * The core loads it at run time from beside victory.exe (tools/xsport puts it there) and uses what the launcher's
 * settings ask for (XSR_INPUT, a chosen output); without the DLL the core reads input and plays sound its own way.
 *
 * Keyboard and mouse, default layout, each key changeable in input.ini ([input], kbm_<name> = <key>):
 *   W A S D left stick      mouse right stick       left button RT      right button LT
 *   Space A   C B   R X   F Y   Q LB   E RB   Shift LS   middle button RS   Tab View   Esc Menu   arrows D-pad
 *   F10 lets the mouse go (and takes it back).
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "port_gfx.h"
#include "port_input.h"

#define API __declspec(dllexport)

/* --------------------------------------------------------------------------------------------------- picture */

static char g_gfx_info[320];

/* Vulkan on the picture window. luid: the Direct3D 12 device's adapter (8 bytes). 1 when ready. */
API int xsr_gfx_open(void *window, const void *luid)
{
    PortGfxConfig c;
    port_gfx_defaults(&c);
    port_gfx_config_from_env(&c);
    c.stretch = 1;   /* the core sizes the picture window to the chosen shape */
    port_gfx_prefer_adapter_luid(luid);
    if (!port_gfx_open(window, &c)) {
        snprintf(g_gfx_info, sizeof g_gfx_info, "%s", port_gfx_error());
        return 0;
    }
    {
        static const char *const names[] = {"nearest", "linear", "FSR 1.0", "DLSS"};
        int s = port_gfx_scaler();
        snprintf(g_gfx_info, sizeof g_gfx_info, "Vulkan on %s, %s%s", port_gfx_device_name(),
                 s >= 0 && s < 4 ? names[s] : "?", c.vsync ? ", vsync" : "");
    }
    return 1;
}

/* One frame from the shared texture; -1 when it could not be shown (xsr_gfx_info says why), else whether the
 * present waited for the monitor. */
API int xsr_gfx_present(void *shared_handle, unsigned format, unsigned width, unsigned height)
{
    int r = port_gfx_present_d3d12(shared_handle, format, width, height);
    if (!r && *port_gfx_error()) {
        snprintf(g_gfx_info, sizeof g_gfx_info, "%s", port_gfx_error());
        return -1;
    }
    return r;
}

API void xsr_gfx_close(void) { port_gfx_close(); }
API const char *xsr_gfx_info(void) { return g_gfx_info; }

/* ----------------------------------------------------------------------------------------------------- input */

typedef struct XsrPad {
    int connected;
    unsigned buttons;          /* PORT_BTN_* */
    float lx, ly, rx, ry;      /* -1..1, up is negative */
    float lt, rt;              /* 0..1 */
} XsrPad;

enum { K_A, K_B, K_X, K_Y, K_LB, K_RB, K_VIEW, K_MENU, K_LS, K_RS, K_UP, K_DOWN, K_LEFT, K_RIGHT, K_LT, K_RT,
       K_FORWARD, K_BACK, K_STRAFE_LEFT, K_STRAFE_RIGHT, K_RELEASE, K_COUNT };
static const char *const kNames[K_COUNT] = {
    "a", "b", "x", "y", "lb", "rb", "view", "menu", "ls", "rs", "up", "down", "left", "right", "lt", "rt",
    "forward", "back", "strafe_left", "strafe_right", "release_mouse"};
static int g_key[K_COUNT] = {
    VK_SPACE, 'C', 'R', 'F', 'Q', 'E', VK_TAB, VK_ESCAPE, VK_SHIFT, VK_MBUTTON, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT,
    VK_RBUTTON, VK_LBUTTON, 'W', 'S', 'A', 'D', VK_F10};
static const unsigned kButton[K_RIGHT + 1] = {
    PORT_BTN_A, PORT_BTN_B, PORT_BTN_X, PORT_BTN_Y, PORT_BTN_LB, PORT_BTN_RB, PORT_BTN_BACK, PORT_BTN_START,
    PORT_BTN_LS, PORT_BTN_RS, PORT_BTN_UP, PORT_BTN_DOWN, PORT_BTN_LEFT, PORT_BTN_RIGHT};

static int g_kbm, g_pads = 1, g_mouse_held = 1, g_started;
static volatile LONG g_paused;   /* xsr_input_pause: the runtime's own menu has the keyboard */
static volatile LONG g_dx, g_dy;
static float g_rx, g_ry;
static LARGE_INTEGER g_last, g_freq;

/* A key by name: a letter or digit, f1..f12, or a word of the table. -1: unknown. */
API int xsr_key_code(const char *s)
{
    static const struct { const char *n; int vk; } t[] = {
        {"space", VK_SPACE}, {"enter", VK_RETURN}, {"esc", VK_ESCAPE}, {"escape", VK_ESCAPE}, {"tab", VK_TAB},
        {"shift", VK_SHIFT}, {"ctrl", VK_CONTROL}, {"alt", VK_MENU}, {"backspace", VK_BACK}, {"capslock", VK_CAPITAL},
        {"up", VK_UP}, {"down", VK_DOWN}, {"left", VK_LEFT}, {"right", VK_RIGHT}, {"mouse1", VK_LBUTTON},
        {"mouse2", VK_RBUTTON}, {"mouse3", VK_MBUTTON}, {"mouse4", VK_XBUTTON1}, {"mouse5", VK_XBUTTON2},
        {"insert", VK_INSERT}, {"delete", VK_DELETE}, {"home", VK_HOME}, {"end", VK_END}, {"pageup", VK_PRIOR},
        {"pagedown", VK_NEXT}, {"none", 0}};
    if (!s[1] && ((*s >= 'a' && *s <= 'z') || (*s >= '0' && *s <= '9')))
        return *s >= 'a' ? *s - 32 : *s;
    if (*s == 'f' && atoi(s + 1) >= 1 && atoi(s + 1) <= 12)
        return VK_F1 + atoi(s + 1) - 1;
    for (size_t i = 0; i < sizeof t / sizeof *t; ++i)
        if (!strcmp(s, t[i].n))
            return t[i].vk;
    return -1;
}

static void read_keys(const char *path)
{
    char line[256];
    int in = 0;
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    while (fgets(line, sizeof line, f)) {
        char *k = line, *v, *e;
        while (*k == ' ' || *k == '\t') ++k;
        if (*k == '[') { in = !_strnicmp(k, "[input]", 7); continue; }
        if (!in || _strnicmp(k, "kbm_", 4) || !(v = strchr(k, '=')))
            continue;
        for (e = v; e > k && (e[-1] == ' ' || e[-1] == '\t'); --e) {}
        *e = 0;
        for (++v; *v == ' ' || *v == '\t'; ++v) {}
        for (e = v + strlen(v); e > v && (unsigned char)e[-1] <= ' '; --e) {}
        *e = 0;
        _strlwr(k);
        _strlwr(v);
        for (int i = 0; i < K_COUNT; ++i)
            if (!strcmp(k + 4, kNames[i]) && xsr_key_code(v) >= 0)
                g_key[i] = xsr_key_code(v);
    }
    fclose(f);
}

static LRESULT CALLBACK raw_proc(HWND h, UINT msg, WPARAM w, LPARAM l)
{
    if (msg == WM_INPUT) {
        RAWINPUT in;
        UINT size = sizeof in;
        if (GetRawInputData((HRAWINPUT)l, RID_INPUT, &in, &size, sizeof(RAWINPUTHEADER)) != (UINT)-1 &&
            in.header.dwType == RIM_TYPEMOUSE && !(in.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE)) {
            InterlockedExchangeAdd(&g_dx, in.data.mouse.lLastX);
            InterlockedExchangeAdd(&g_dy, in.data.mouse.lLastY);
        }
    }
    return DefWindowProcW(h, msg, w, l);
}

static DWORD WINAPI raw_thread(void *unused)
{
    WNDCLASSW wc = {0};
    RAWINPUTDEVICE rid = {1, 2, RIDEV_INPUTSINK, NULL};
    MSG m;
    (void)unused;
    wc.lpfnWndProc = raw_proc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.lpszClassName = L"XsrRawMouse";
    RegisterClassW(&wc);
    rid.hwndTarget = CreateWindowExW(0, wc.lpszClassName, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, NULL, wc.hInstance, NULL);
    if (!rid.hwndTarget || !RegisterRawInputDevices(&rid, 1, sizeof rid))
        return 0;
    while (GetMessageW(&m, NULL, 0, 0) > 0)
        DispatchMessageW(&m);
    return 0;
}

/* The game's window when it is the one in front, else NULL. */
static HWND front_window(void)
{
    HWND w = GetForegroundWindow();
    DWORD pid = 0;
    if (w) GetWindowThreadProcessId(w, &pid);
    return pid == GetCurrentProcessId() ? w : NULL;
}

static int down(int k) { return g_key[k] && (GetAsyncKeyState(g_key[k]) & 0x8000) != 0; }
static int is_mouse(int k)
{
    int v = g_key[k];
    return v == VK_LBUTTON || v == VK_RBUTTON || v == VK_MBUTTON || v == VK_XBUTTON1 || v == VK_XBUTTON2;
}

/* The pad a keyboard state and a mouse movement make (no system calls: the part the test checks).
 * keys[k]: K_* held; dx, dy: mouse counts since the last call; dt_ms: time since it; sensitivity in %. */
static void kbm_to_pad(XsrPad *p, const int *keys, long dx, long dy, float dt_ms, int mouse_held, int sensitivity)
{
    for (int k = 0; k <= K_RIGHT; ++k)
        if (keys[k])
            p->buttons |= kButton[k];
    if (keys[K_LT]) { p->lt = 1.0f; p->buttons |= PORT_BTN_LT; }
    if (keys[K_RT]) { p->rt = 1.0f; p->buttons |= PORT_BTN_RT; }
    {
        float x = (float)(keys[K_STRAFE_RIGHT] - keys[K_STRAFE_LEFT]), y = (float)(keys[K_BACK] - keys[K_FORWARD]);
        if (x != 0.0f && y != 0.0f) { x *= 0.70710678f; y *= 0.70710678f; }
        if (x != 0.0f || y != 0.0f) { p->lx = x; p->ly = y; }
    }
    if (mouse_held) {
        /* Mouse speed (counts per millisecond) as stick deflection, eased so uneven polls do not shake the camera. */
        float gain = 0.88f * (float)sensitivity / 100.0f;
        float tx = dt_ms > 0.0f ? (float)dx / dt_ms * gain : 0.0f;
        float ty = dt_ms > 0.0f ? (float)dy / dt_ms * gain : 0.0f;
        g_rx += (tx - g_rx) * 0.5f;
        g_ry += (ty - g_ry) * 0.5f;
        if (fabsf(g_rx) < 0.01f) g_rx = 0.0f;
        if (fabsf(g_ry) < 0.01f) g_ry = 0.0f;
        if (g_rx != 0.0f || g_ry != 0.0f) {
            p->rx = g_rx < -1.0f ? -1.0f : g_rx > 1.0f ? 1.0f : g_rx;
            p->ry = g_ry < -1.0f ? -1.0f : g_ry > 1.0f ? 1.0f : g_ry;
        }
    } else {
        g_rx = g_ry = 0.0f;
    }
}

static void read_kbm(XsrPad *p, float dt_ms)
{
    static int release_was, clipped;
    HWND w = g_paused ? NULL : front_window();
    LONG dx = InterlockedExchange(&g_dx, 0), dy = InterlockedExchange(&g_dy, 0);
    int release = w && down(K_RELEASE), held, keys[K_COUNT];
    if (release && !release_was)
        g_mouse_held = !g_mouse_held;
    release_was = release;
    held = w && g_mouse_held;
    if (held) {
        RECT r;
        POINT o = {0, 0};
        GetClientRect(w, &r);
        ClientToScreen(w, &o);
        OffsetRect(&r, o.x, o.y);
        ClipCursor(&r);
        clipped = 1;
    } else if (clipped) {
        ClipCursor(NULL);
        clipped = 0;
    }
    if (!w) {
        g_rx = g_ry = 0.0f;
        return;
    }
    for (int k = 0; k < K_COUNT; ++k)
        keys[k] = down(k) && (held || !is_mouse(k));
    kbm_to_pad(p, keys, dx, dy, dt_ms, held, port_input_settings()->mouse_sensitivity);
}

/* For the test: the pad for the named keys held ("forward,strafe_right,a,rt") and a mouse movement. */
API void xsr_input_simulate(const char *held_names, long dx, long dy, float dt_ms, XsrPad *out)
{
    int keys[K_COUNT] = {0};
    XsrPad p = {0};
    char buf[256], *tok, *ctx = NULL;
    snprintf(buf, sizeof buf, "%s", held_names ? held_names : "");
    for (tok = strtok_s(buf, ",", &ctx); tok; tok = strtok_s(NULL, ",", &ctx))
        for (int k = 0; k < K_COUNT; ++k)
            if (!strcmp(tok, kNames[k]))
                keys[k] = 1;
    g_rx = g_ry = 0.0f;
    kbm_to_pad(&p, keys, dx, dy, dt_ms, 1, 100);
    kbm_to_pad(&p, keys, dx, dy, dt_ms, 1, 100);   /* twice: past the easing's first half step */
    p.connected = 1;
    *out = p;
}

/* dir: the folder with SDL3.dll and gamecontrollerdb.txt. The game's input.ini is in PORT_INPUT_GAME_DIR (the
 * launcher's port folder), else in dir. XSR_INPUT=pads|kbm|all (1: all) chooses what is read. Returns 1 when
 * something will be. */
API int xsr_input_start(const char *dir)
{
    char path[MAX_PATH * 2], mode[32] = "all";
    const char *appdata = getenv("APPDATA"), *m = getenv("XSR_INPUT"), *game = getenv("PORT_INPUT_GAME_DIR");
    if (g_started)
        return g_pads || g_kbm;
    g_started = 1;
    if (!game || !*game)
        game = dir;
    if (m && *m && strcmp(m, "1")) snprintf(mode, sizeof mode, "%s", m);
    g_pads = !strcmp(mode, "pads") || !strcmp(mode, "all");
    g_kbm = !strcmp(mode, "kbm") || !strcmp(mode, "all");
    if (g_pads && !port_input_start(dir, game))
        g_pads = 0;
    if (g_kbm) {
        if (appdata) {
            snprintf(path, sizeof path, "%s\\port-launcher\\input.ini", appdata);
            read_keys(path);
        }
        snprintf(path, sizeof path, "%s\\input.ini", game);
        read_keys(path);
        CloseHandle(CreateThread(NULL, 0, raw_thread, NULL, 0, NULL));
    }
    QueryPerformanceFrequency(&g_freq);
    QueryPerformanceCounter(&g_last);
    return g_pads || g_kbm;
}

/* The player's pad now; call a few hundred times a second from one thread. 1 when a pad should be plugged in. */
API int xsr_input_poll(XsrPad *out)
{
    XsrPad p = {0};
    LARGE_INTEGER now;
    float dt_ms;
    QueryPerformanceCounter(&now);
    dt_ms = (float)((double)(now.QuadPart - g_last.QuadPart) * 1000.0 / (double)(g_freq.QuadPart ? g_freq.QuadPart : 1));
    g_last = now;
    if (g_pads) {
        PortPad pad;
        port_input_update();
        port_input_pad(0, &pad);
        if (pad.connected) {
            p.connected = 1;
            p.buttons = pad.buttons;
            p.lx = pad.lx; p.ly = pad.ly; p.rx = pad.rx; p.ry = pad.ry;
            p.lt = pad.lt; p.rt = pad.rt;
        }
    }
    if (g_kbm) {
        p.connected = 1;
        read_kbm(&p, dt_ms);
    }
    *out = p;
    return p.connected;
}

API void xsr_input_rumble(float low, float high)
{
    if (g_pads)
        port_input_rumble(0, low, high);
}

/* ------------------------------------------------------------------------------------------------------ sound */

/* The output the player chose in the launcher ([audio] output= of input.ini in PORT_INPUT_GAME_DIR, over the global
 * one): its name (UTF-8, "" for the system default) and its endpoint id for XAudio2's CreateMasteringVoice and
 * IMMDeviceEnumerator::GetDevice (NULL for the default or when it is not connected; uses COM on the calling thread). */
API const char *xsr_audio_output(void) { return port_input_audio_output(NULL); }
API const wchar_t *xsr_audio_endpoint(void) { return port_input_audio_endpoint(NULL, 0); }

/* The ASIO interface of the launcher's [asio] section (port_input_asio_*): the runtime opens it, asks whether its
 * output runs (PORT_ASIO_OUTPUT) and writes the game's final mix there in place of its usual device. The microphone
 * and instrument inputs are not used by the runtime (no capture path). */
API int xsr_asio_start(void) { return port_input_asio_start(NULL); }
API int xsr_asio_has(int source) { return port_input_asio_has(source); }
API int xsr_asio_write_s16(const int16_t *pcm, int frames, int channels, int rate)
{
    return port_input_asio_write_s16(pcm, frames, channels, rate);
}
API void xsr_asio_stop(void) { port_input_asio_stop(); }

/* 1: the keyboard and mouse pad reads nothing and lets the mouse go (the runtime's own menu has the keyboard);
 * 0: it reads again. Any thread. */
API void xsr_input_pause(int paused)
{
    InterlockedExchange(&g_paused, paused ? 1 : 0);
}
