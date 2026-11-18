/* Reference Arduino Mega bridge for a PWM+DIR H-bridge, NOT a controller-
 * specific pinout. Set measured constants, pins and PID gains before enabling.
 * Encoder A uses CHANGE interrupts (x2 decoding); measure effective ticks/rev.
 * A hardware E-stop must ALSO interrupt motor enable independently of the MCU.
 */
#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

const bool HARDWARE_CONFIGURED = false;
const float WHEEL_RADIUS_M = 0.0f;             // measured, for documentation
const float TICKS_PER_WHEEL_REVOLUTION = 0.0f; // after gearing and x2 decoding
const float MAX_WHEEL_RAD_S = 0.0f;
const uint8_t ENC_L_A=2, ENC_R_A=3, ENC_L_B=22, ENC_R_B=23;
const uint8_t PWM_L=5, PWM_R=6, DIR_L=24, DIR_R=25, ENABLE_PIN=26;
const uint8_t ESTOP_HEALTHY_PIN=27; // NC contact to GND; broken wire -> stop
const int ENCODER_L_SIGN=1, ENCODER_R_SIGN=1;
const int MOTOR_L_SIGN=1, MOTOR_R_SIGN=1;
const float KP=0.0f, KI=0.0f; // tune with wheels raised, then under load

volatile int32_t ticksL=0, ticksR=0;
float targetL=0, targetR=0, integralL=0, integralR=0;
uint32_t lastCommand=0, lastControl=0, lastReport=0, appliedSeq=0;
uint16_t commandTTL=200;
uint8_t faults=0;
bool wasMoving=false;
int32_t prevL=0, prevR=0;
char lineBuffer[128];
size_t lineLength=0;
bool discardLine=false;

void leftEncoder() {
  ticksL += (digitalRead(ENC_L_A)==digitalRead(ENC_L_B) ? 1 : -1)*ENCODER_L_SIGN;
}
void rightEncoder() {
  ticksR += (digitalRead(ENC_R_A)==digitalRead(ENC_R_B) ? 1 : -1)*ENCODER_R_SIGN;
}
bool configured() {
  return HARDWARE_CONFIGURED && TICKS_PER_WHEEL_REVOLUTION>0 &&
         WHEEL_RADIUS_M>0 && MAX_WHEEL_RAD_S>0 && KP>0;
}
void halt() {
  targetL=targetR=integralL=integralR=0;
  analogWrite(PWM_L,0); analogWrite(PWM_R,0);
  digitalWrite(ENABLE_PIN,LOW);
}
void outputWheel(uint8_t pwm, uint8_t dir, float target, float measured,
                 float &integral, float dt, int sign) {
  if (target==0) {
    integral=0;
    if (fabs(measured)<0.05f) { analogWrite(pwm,0); return; }
    // Fresh zero-speed requests actively oppose wheel motion. This requires
    // a driver/power stage that supports bidirectional braking torque.
    float braking=constrain(-KP*measured,-255.0f,255.0f)*sign;
    digitalWrite(dir,braking>=0 ? HIGH : LOW);
    analogWrite(pwm,(int)fabs(braking));
    return;
  }
  float error=target-measured;
  integral=constrain(integral+error*dt,-100.0f,100.0f);
  float output=constrain(KP*error+KI*integral,-255.0f,255.0f)*sign;
  digitalWrite(dir,output>=0 ? HIGH : LOW);
  analogWrite(pwm,(int)fabs(output));
}
bool unsignedNumber(const char* s, uint32_t &out) {
  if (!s || !*s || *s=='-') return false;
  char* end; unsigned long value=strtoul(s,&end,10);
  if (*end) return false;
  out=(uint32_t)value; return true;
}
bool realNumber(const char* s, float &out) {
  if (!s || !*s) return false;
  char* end; out=strtod(s,&end);
  return !*end && isfinite(out);
}
void acceptLine(char* line) {
  char* save=nullptr;
  char* kind=strtok_r(line,",",&save);
  char* seqText=strtok_r(nullptr,",",&save);
  char* leftText=strtok_r(nullptr,",",&save);
  char* rightText=strtok_r(nullptr,",",&save);
  char* ttlText=strtok_r(nullptr,",",&save);
  uint32_t seq,ttl; float left,right;
  bool valid=kind && !strcmp(kind,"D") &&
    unsignedNumber(seqText,seq) && realNumber(leftText,left) &&
    realNumber(rightText,right) && unsignedNumber(ttlText,ttl) &&
    !strtok_r(nullptr,",",&save) && ttl>=50 && ttl<=250 && seq>appliedSeq;
  if (!valid) { halt(); faults|=8; return; }
  bool zero=(left==0 && right==0);
  if (!zero && (!configured() || fabs(left)>MAX_WHEEL_RAD_S || fabs(right)>MAX_WHEEL_RAD_S)) {
    halt(); faults|=4; return;
  }
  bool estopHealthy=digitalRead(ESTOP_HEALTHY_PIN)==LOW;
  if (zero && estopHealthy) faults=0; // host fault remains latched until restart
  if (!estopHealthy) faults|=2;
  if (faults && !zero) { halt(); return; }
  targetL=left; targetR=right;
  appliedSeq=seq; commandTTL=ttl; lastCommand=millis(); wasMoving=!zero;
  if (zero) integralL=integralR=0;
}
void setup() {
  pinMode(PWM_L,OUTPUT); pinMode(PWM_R,OUTPUT);
  pinMode(DIR_L,OUTPUT); pinMode(DIR_R,OUTPUT); pinMode(ENABLE_PIN,OUTPUT);
  pinMode(ESTOP_HEALTHY_PIN,INPUT_PULLUP);
  pinMode(ENC_L_A,INPUT_PULLUP); pinMode(ENC_L_B,INPUT_PULLUP);
  pinMode(ENC_R_A,INPUT_PULLUP); pinMode(ENC_R_B,INPUT_PULLUP);
  halt(); Serial.begin(115200);
  attachInterrupt(digitalPinToInterrupt(ENC_L_A),leftEncoder,CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_R_A),rightEncoder,CHANGE);
  lastControl=lastReport=millis();
}
void loop() {
  // Bound parsing work so a serial flood cannot starve the watchdog.
  for (uint8_t budget=0; budget<64 && Serial.available(); ++budget) {
    char c=Serial.read();
    if (c=='\n') {
      if (!discardLine) { lineBuffer[lineLength]=0; acceptLine(lineBuffer); }
      lineLength=0; discardLine=false;
    } else if (c!='\r' && !discardLine) {
      if (lineLength+1>=sizeof(lineBuffer)) { discardLine=true; halt(); faults|=8; }
      else lineBuffer[lineLength++]=c;
    }
  }
  uint32_t now=millis();
  if (digitalRead(ESTOP_HEALTHY_PIN)!=LOW) { faults|=2; halt(); }
  if (appliedSeq>0 && (uint32_t)(now-lastCommand)>commandTTL) {
    if (wasMoving) faults|=1;
    wasMoving=false; halt();
  }
  if (now-lastControl>=20) {
    float dt=(uint32_t)(now-lastControl)/1000.0f; lastControl=now;
    noInterrupts(); int32_t left=ticksL,right=ticksR; interrupts();
    int32_t dl=(int32_t)((uint32_t)left-(uint32_t)prevL);
    int32_t dr=(int32_t)((uint32_t)right-(uint32_t)prevR);
    prevL=left; prevR=right;
    if (!configured() || dt>0.1f) faults|=4;
    if (faults) halt();
    else {
      float factor=2*PI/TICKS_PER_WHEEL_REVOLUTION/dt;
      bool fresh=(uint32_t)(now-lastCommand)<=commandTTL;
      bool moving=(targetL!=0 || targetR!=0 || abs(dl)>0 || abs(dr)>0);
      digitalWrite(ENABLE_PIN,(fresh && moving) ? HIGH : LOW);
      if (!fresh) halt();
      else {
        outputWheel(PWM_L,DIR_L,targetL,dl*factor,integralL,dt,MOTOR_L_SIGN);
        outputWheel(PWM_R,DIR_R,targetR,dr*factor,integralR,dt,MOTOR_R_SIGN);
      }
    }
  }
  if (now-lastReport>=50 && Serial.availableForWrite()>=60) {
    lastReport=now;
    noInterrupts(); int32_t left=ticksL,right=ticksR; interrupts();
    Serial.print("E,"); Serial.print(appliedSeq); Serial.print(',');
    Serial.print(now); Serial.print(','); Serial.print(left); Serial.print(',');
    Serial.print(right); Serial.print(','); Serial.print(faults); Serial.println(",1");
  }
}
