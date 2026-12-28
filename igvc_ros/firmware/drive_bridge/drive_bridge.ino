// Reference PWM+DIR driver for Arduino Uno/Nano. Set the actual pins and
// electrical levels and verify the driver truth table before enabling.
// A separate mechanical/wireless E-stop must interrupt the power-stage enable.
#include <Arduino.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

constexpr bool HARDWARE_CONFIGURED = false;
constexpr uint8_t LEFT_PWM = 5, RIGHT_PWM = 6;
constexpr uint8_t LEFT_DIR = 7, RIGHT_DIR = 8;
constexpr uint8_t DRIVER_ENABLE = 9, ESTOP_SENSE = 10, START_BUTTON = 11;
constexpr uint8_t SAFETY_LIGHT = 12;
constexpr uint8_t LEFT_FORWARD = HIGH, RIGHT_FORWARD = HIGH;
constexpr uint8_t MAX_PWM = 0;  // set after measured ground speed testing
constexpr unsigned long WATCHDOG_MS = 140;

unsigned long session = 0, sequence = 0, lastCommand = 0, lastReport = 0;
unsigned long changedAt = 0;
bool enabled = false, button = false, rawButton = false, fault = false, automatic = false;
char line[80];
size_t length = 0;
bool discard = false;

void stopDrive() {
  digitalWrite(DRIVER_ENABLE, LOW);
  analogWrite(LEFT_PWM, 0);
  analogWrite(RIGHT_PWM, 0);
  enabled = false;
}

bool healthy() {
  return HARDWARE_CONFIGURED && MAX_PWM > 0 && !fault && digitalRead(ESTOP_SENSE) == LOW;
}

bool number(const char* token, unsigned long& value) {
  if (!token || !*token) return false;
  value = 0;
  for (const char* c = token; *c; ++c) {
    if (*c < '0' || *c > '9') return false;
    unsigned digit = *c - '0';
    if (value > (0xffffffffUL - digit) / 10) return false;
    value = value*10 + digit;
  }
  return true;
}

char* nextField(char*& cursor) {
  char* field = cursor;
  if (cursor) {
    cursor = strchr(cursor, ',');
    if (cursor) *cursor++ = 0;
  }
  return field;
}

uint16_t checksum(const char* text) {
  uint16_t crc = 0xFFFF;
  while (*text) {
    crc ^= uint16_t(uint8_t(*text++)) << 8;
    for (uint8_t bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
    }
  }
  return crc;
}

void accept(char* text) {
  char* suffix = strrchr(text, ',');
  if (!suffix || strlen(suffix + 1) != 4) {
    stopDrive();
    fault = true;
    return;
  }
  *suffix++ = 0;
  char* end = nullptr;
  unsigned long received = strtoul(suffix, &end, 16);
  if (*end || received != checksum(text)) {
    stopDrive();
    fault = true;
    return;
  }
  char* context = text;
  const char* kind = nextField(context);
  unsigned long id, seq, left, right, autonomous;
  if (!kind || !number(nextField(context), id) || !id) {
    stopDrive();
    fault = true;
    return;
  }
  if (!strcmp(kind, "H") && !context) {
    stopDrive();
    session = id;
    sequence = 0;
    fault = false;
    automatic = false;
    return;
  }
  if (strcmp(kind, "D") || id != session
      || !number(nextField(context), seq) || seq <= sequence
      || !number(nextField(context), left) || left > MAX_PWM
      || !number(nextField(context), right) || right > MAX_PWM
      || !number(nextField(context), autonomous) || autonomous > 1
      || (!autonomous && (left || right))
      || context) {
    stopDrive();
    fault = true;
    return;
  }
  sequence = seq;
  lastCommand = millis();
  automatic = autonomous && healthy();
  if (!healthy() || !(left || right)) {
    stopDrive();
    return;
  }
  analogWrite(LEFT_PWM, left);
  analogWrite(RIGHT_PWM, right);
  digitalWrite(DRIVER_ENABLE, HIGH);
  enabled = true;
}

void setup() {
  pinMode(DRIVER_ENABLE, OUTPUT);
  pinMode(LEFT_PWM, OUTPUT);
  pinMode(RIGHT_PWM, OUTPUT);
  pinMode(LEFT_DIR, OUTPUT);
  pinMode(RIGHT_DIR, OUTPUT);
  pinMode(ESTOP_SENSE, INPUT_PULLUP);  // healthy contact closed to ground
  pinMode(START_BUTTON, INPUT_PULLUP);
  pinMode(SAFETY_LIGHT, OUTPUT);
  digitalWrite(SAFETY_LIGHT, HIGH);
  digitalWrite(LEFT_DIR, LEFT_FORWARD);
  digitalWrite(RIGHT_DIR, RIGHT_FORWARD);
  stopDrive();
  Serial.begin(115200);
}

void loop() {
  unsigned long now = millis();
  if (digitalRead(ESTOP_SENSE) != LOW || (automatic && now-lastCommand > WATCHDOG_MS)) {
    if (enabled) fault = true;
    stopDrive();
    automatic = false;
  }
  for (uint8_t budget = 0; budget < 48 && Serial.available(); ++budget) {
    char c = Serial.read();
    if (c == '\n') {
      if (!discard) {
        line[length] = 0;
        accept(line);
      }
      length = 0;
      discard = false;
    } else if (c != '\r' && !discard) {
      if (length < sizeof(line)-1) line[length++] = c;
      else {
        discard = true;
        stopDrive();
        fault = true;
      }
    }
  }
  bool latest = digitalRead(START_BUTTON) == LOW;
  if (latest != rawButton) {
    rawButton = latest;
    changedAt = now;
  }
  if (now-changedAt >= 35) button = rawButton;
  digitalWrite(SAFETY_LIGHT, (automatic && healthy()) ? ((now/250)%2 == 0) : HIGH);
  if (now-lastReport >= 40 && Serial.availableForWrite() >= 42) {
    lastReport = now;
    char status[32], record[40];
    snprintf(status, sizeof(status), "S,%lu,%lu,%u,%u,%u", session, sequence,
             healthy() ? 1u : 0u, button ? 1u : 0u, enabled ? 1u : 0u);
    snprintf(record, sizeof(record), "%s,%04X\n", status, unsigned(checksum(status)));
    Serial.print(record);
  }
}
