// Host shim: TwoWire talking to a simulated MAX30102 (fifo_sim.cpp).
#pragma once
#include "Arduino.h"
class TwoWire {
 public:
  bool begin(int, int, uint32_t) { return true; }
  void end() {}
  void setTimeOut(uint16_t ms) { timeoutMs = ms; }
  void beginTransmission(uint8_t) { txLen = 0; }
  size_t write(uint8_t b) { if (txLen < sizeof(tx)) tx[txLen++] = b; return 1; }
  uint8_t endTransmission(bool stop = true);
  uint8_t requestFrom(uint8_t addr, uint8_t n);
  int read() { return rxPos < rxLen ? rx[rxPos++] : -1; }
  uint16_t timeoutMs = 50;
  uint8_t tx[8]; size_t txLen = 0;
  uint8_t rx[256]; size_t rxLen = 0, rxPos = 0;
};
extern TwoWire Wire;
