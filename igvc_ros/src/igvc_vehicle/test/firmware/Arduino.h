#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

using std::size_t;
using std::uint8_t;
using std::uint16_t;
constexpr uint8_t LOW = 0, HIGH = 1, OUTPUT = 1, INPUT_PULLUP = 2;
extern unsigned long simulatedMillis;
extern int pins[32];
inline void digitalWrite(uint8_t pin, int value) { pins[pin] = value; }
inline void analogWrite(uint8_t pin, int value) { pins[pin] = value; }
inline int digitalRead(uint8_t pin) { return pins[pin]; }
inline void pinMode(uint8_t, int) {}
inline unsigned long millis() { return simulatedMillis; }

struct SerialMock {
  std::string input;
  std::string output;
  int available() { return input.size(); }
  int availableForWrite() { return 64; }
  int read() {
    int value = input.front();
    input.erase(0, 1);
    return value;
  }
  void begin(int) {}
  void print(const char* text) { output = text; }
};

extern SerialMock Serial;
