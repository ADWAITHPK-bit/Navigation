#include <cassert>

#include "drive_bridge.ino"

unsigned long simulatedMillis = 0;
int pins[32] = {};
SerialMock Serial;

void send(const char* payload) {
  char record[80];
  snprintf(record, sizeof(record), "%s,%04X\n", payload, unsigned(checksum(payload)));
  Serial.input = record;
  loop();
}

int main() {
  pins[START_BUTTON] = HIGH;
  pins[ESTOP_SENSE] = LOW;
  setup();
  assert(checksum("123456789") == 0x29B1);
  assert(pins[DRIVER_ENABLE] == LOW && pins[SAFETY_LIGHT] == HIGH);
  send("H,42");
  assert(session == 42 && sequence == 0);
  send("D,42,1,0,0,0");
  assert(sequence == 1 && pins[DRIVER_ENABLE] == LOW);
  send("D,42,2,1,1,1");
  assert(fault && !enabled);
  send("H,43");
  assert(!fault && session == 43 && sequence == 0);
  Serial.input = "D,43,1,0,0,0,0000\n";
  loop();
  assert(fault && !enabled);
  simulatedMillis = 50;
  loop();
  assert(Serial.output.rfind("S,43,0,0,0,0,", 0) == 0);
}
