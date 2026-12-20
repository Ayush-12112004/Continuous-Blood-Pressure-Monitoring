// Host shim: just enough of Arduino for sensor.h, driven by a simulated clock.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <algorithm>
#include <cmath>
extern uint64_t g_simUs;                       // simulated time
void simAdvance(uint64_t us);                  // moves time and the simulated sensor
inline uint32_t micros() { return (uint32_t)g_simUs; }
inline uint32_t millis() { return (uint32_t)(g_simUs / 1000); }
inline void delay(uint32_t ms) { simAdvance((uint64_t)ms * 1000); }
using std::min;
using std::max;
