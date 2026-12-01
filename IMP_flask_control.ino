#include <Servo.h>
#include <NewPing.h>
#include <TinyGPS++.h>
#include <Wire.h>
#include <Adafruit_QMC5883P.h>
#include <RPC.h>
#include <Adafruit_Sensor.h>
#include <mbed.h>
#include <Arduino_GigaDisplay_GFX.h>
#include <Arduino_GigaDisplayTouch.h>
#include <Arduino.h>

// -------------------------------------------------------------
// DISPLAY INITIALIZATION & COLOR MACROS
// -------------------------------------------------------------
#define GC9A01A_CYAN    0x07FF
#define GC9A01A_RED     0xF800
#define GC9A01A_BLUE    0x001F
#define GC9A01A_GREEN   0x07E0
#define GC9A01A_MAGENTA 0xF81F
#define GC9A01A_WHITE   0xFFFF
#define GC9A01A_BLACK   0x0000
#define GC9A01A_YELLOW  0xFFE0

GigaDisplay_GFX display;

// -------------------------------------------------------------
// SENSOR MODULES INITIALIZATION
// -------------------------------------------------------------
TinyGPSPlus gps;
Adafruit_QMC5883P compass = Adafruit_QMC5883P();

struct GPSData {
  double latitude;
  double longitude;
  uint8_t satellites;
  bool fix;
} currentGPS = {0.0, 0.0, 0, false};

int currentHeading = 0; 
float imuRoll = 0;
float imuPitch = 0;
float imuGyroZ = 0;

unsigned long lastPiPacketReceived = 0;
unsigned long lastFlaskGpsSend = 0;

// -------------------------------------------------------------
// MOTOR AND SENSOR PIN CONFIGURATION
// -------------------------------------------------------------
const int R_EN = 23;   
const int R_RPWM = 4;
const int R_LPWM = 5;   
const int L_EN = 27;
const int L_RPWM = 6;   
const int L_LPWM = 7;   
const int LED_INDICATOR = 31;
const int BUZZER_PIN = 40;

const int TRIG_F = 22, ECHO_F = 24;
const int TRIG_L = 26, ECHO_L = 28;
const int TRIG_R = 30, ECHO_R = 32;
const int TRIG_B = 34, ECHO_B = 36;

int ObstacleFront = 0;
int ObstacleLeft  = 0;
int ObstacleRight = 0;
int ObstacleBack  = 0;
uint8_t sensorIndex = 0; 

int currentPanAngle = 135;
int currentTiltAngle = 95;
int16_t x_offset = 0; 
int16_t y_offset = 0;
unsigned long lastSensorScan = 0;
unsigned long lastCompassScan = 0;
float fallbackLat = 0.0;
float fallbackLon = 0.0;
int fixStatus = 0;       

unsigned long lastImuScan = 0;
const unsigned long LINK_TIMEOUT = 2000;
bool isConnected = false;
String uartStatusMessage = "LISTENING FOR TELEMETRY...";

// Autonomous & Avoidance State Variables
String piCommand = "IDLE";
bool piEmergencyStop = false;
int targetSteeringError = 0; 
int targetBaseSpeed = 0;
unsigned long lastUIUpdate = 0;
String piStatus = "NONE";
int currentDriveMode = 11;
int joystickAngle = 0;
int joystickForce = 0;

enum AvoidState {
  AVOID_NONE,
  AVOID_BACKUP,
  AVOID_TURN,
  AVOID_PROBE,
  AVOID_HOLD
};

AvoidState avoidState = AVOID_NONE;
unsigned long avoidStateStart = 0;
unsigned long frontClearSince = 0;
int avoidTurnDir = 0; // -1 = turn left, +1 = turn right
uint8_t avoidRetryCount = 0;
const uint8_t MAX_AVOID_RETRIES = 3;

// Avoidance Timing Constants (ms)
const unsigned long AVOID_BACKUP_MS = 400;
const unsigned long AVOID_TURN_MS   = 450;
const unsigned long AVOID_PROBE_MS  = 300;
const unsigned long HOLD_DURATION_MS = 2500;
const unsigned long HOLD_CLEAR_DEBOUNCE_MS = 350;

// Avoidance Motor Speed Constants (PWM)
const int AVOID_BACKUP_SPEED = 150;
const int AVOID_TURN_SPEED   = 150;
const int AVOID_PROBE_SPEED  = 140;

// Servo Declaration
Servo panServo;
Servo tiltServo;
const int Pan = 2;
const int Tilt = 3;

// -------------------------------------------------------------
// HELPER FUNCTIONS FOR ULTRASONIC SENSORS
// -------------------------------------------------------------
int getSensorDistance(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(4);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);
  
  long duration = pulseIn(echoPin, HIGH, 5800); 
  if (duration == 0) return 0;
  
  int distance = duration * 0.034 / 2;
  if (distance > 2 && distance <= 40) return 1;
  return 0;
}

// -------------------------------------------------------------
// HW-039 MOTOR DRIVER FUNCTIONS
// -------------------------------------------------------------
void move(int RMotorP, int RMotorN, int LMotorP, int LMotorN) {
  digitalWrite(R_EN, HIGH); 
  digitalWrite(L_EN, HIGH);  
  analogWrite(R_RPWM, RMotorP);
  analogWrite(R_LPWM, RMotorN);
  analogWrite(L_RPWM, LMotorP);
  analogWrite(L_LPWM, LMotorN);
}

void move_forward(int Speed = 200) { move(Speed, 0, 0, Speed); }
void move_backward(int Speed = 200) { move(0, Speed, Speed, 0); }
void move_left(int SpeedR = 200, int SpeedL = 100) { move(SpeedR, 0, 0, SpeedL); }    
void move_right(int SpeedR = 100, int SpeedL = 200) { move(SpeedR, 0, 0, SpeedL); }
void move_stop() { move(0, 0, 0, 0); }
void turn_spot_left(int Speed = 200)  { move(0, Speed, 0, Speed); }
void turn_spot_right(int Speed = 200) { move(Speed, 0, Speed, 0); }

void resetAvoidance() {
  avoidState = AVOID_NONE;
  avoidTurnDir = 0;
  avoidRetryCount = 0;
  avoidStateStart = 0;
  frontClearSince = 0;
}

// HW-039 motor driver for tracking:
// leftSpeed  -> L_LPWM (forward) / L_RPWM (reverse)
// rightSpeed -> R_RPWM (forward) / R_LPWM (reverse)
void TrackingSpeed(int leftSpeed, int rightSpeed) {
  int r_rpwm = 0, r_lpwm = 0;
  int l_rpwm = 0, l_lpwm = 0;

  if (leftSpeed > 0) {
    l_lpwm = constrain(leftSpeed, 0, 150);
    l_rpwm = 0;
  } else if (leftSpeed < 0) {
    l_lpwm = 0;
    l_rpwm = constrain(abs(leftSpeed), 0, 150);
  }

  if (rightSpeed > 0) {
    r_rpwm = constrain(rightSpeed, 0, 150);
    r_lpwm = 0;
  } else if (rightSpeed < 0) {
    r_rpwm = 0;
    r_lpwm = constrain(abs(rightSpeed), 0, 150);
  }

  move(r_rpwm, r_lpwm, l_rpwm, l_lpwm);
}

// Servo helper
void moveServo(Servo &s, int degrees, int maxDegrees) {
  int pulse = map(degrees, 0, maxDegrees, 500, 2500);
  s.writeMicroseconds(pulse);
}

// -------------------------------------------------------------
// STATIC UI INITIALIZATION
// -------------------------------------------------------------
void setupUI() {
  display.fillScreen(GC9A01A_BLACK);
  display.fillRect(0, 0, 800, 60, GC9A01A_BLUE);
  display.setCursor(110, 18);
  display.setTextSize(3);
  display.setTextColor(GC9A01A_WHITE);
  display.print("ROBOT CONTROL SYSTEM INFORMATION");

  display.drawFastVLine(400, 70, 290, GC9A01A_BLUE);

  display.setTextSize(2);
  display.setTextColor(GC9A01A_WHITE);
  display.setCursor(30, 75);  display.print("LINK STATUS : ");
  display.setCursor(30, 105); display.print("DRIVE MODE  : ");
  display.setCursor(30, 135); display.print("PAN ANGLE   : ");
  display.setCursor(30, 165); display.print("TILT ANGLE  : ");
  
  display.drawFastHLine(30, 195, 350, GC9A01A_BLUE);
  display.setCursor(30, 210); display.print("GPS LAT : ");
  display.setCursor(30, 240); display.print("GPS LON : ");
  display.setCursor(30, 270); display.print("SATS/LCK: ");
  display.setCursor(30, 300); display.print("COMPASS : ");
  display.setCursor(30, 330); display.print("IMU ROLL: ");
  display.setCursor(30, 355); display.print("IMU PCH : ");

  display.setCursor(420, 75);  display.print("PI 5 CMD  : ");
  display.setCursor(420, 110); display.print("TRACKING  : ");
  display.setCursor(420, 145); display.print("AVOID     : ");
  display.setCursor(420, 180); display.print("FRONT:");
  display.setCursor(595, 180); display.print("BACK :");
  display.setCursor(420, 215); display.print("LEFT :");
  display.setCursor(595, 215); display.print("RIGHT:");

  display.drawRect(30, 380, 740, 65, GC9A01A_WHITE);
  display.setCursor(50, 402);
  display.setTextSize(2);
  display.setTextColor(GC9A01A_WHITE);
  display.print("UART STATUS: LISTENING FOR TELEMETRY...");
}

// -------------------------------------------------------------
// DYNAMIC UI DRAWING ROUTINE (REDRAWS ONLY CHANGED FIELDS)
// -------------------------------------------------------------
void updateUI() {
  static bool initialized = false;
  static bool prevConnected = false;
  static int prevDriveMode = -999;
  static int prevPanAngle = -999;
  static int prevTiltAngle = -999;
  static bool prevGpsFix = false;
  static double prevLat = 0.0;
  static double prevLon = 0.0;
  static uint8_t prevSats = 255;
  static int prevHeading = -999;
  static float prevRoll = -999.0f;
  static float prevPitch = -999.0f;
  static String prevPiCommand = "";
  static String prevPiStatus = "";
  static AvoidState prevAvoidState = (AvoidState)-1;
  static uint8_t prevAvoidRetryCount = 255;
  static int prevHoldTenths = -1;
  static int prevObsFront = -1;
  static int prevObsBack = -1;
  static int prevObsLeft = -1;
  static int prevObsRight = -1;
  static String prevUartStatus = "";

  display.setTextSize(2);

  if (!initialized || isConnected != prevConnected) {
    prevConnected = isConnected;
    display.setCursor(200, 75);
    if (isConnected) {
      display.setTextColor(GC9A01A_GREEN, GC9A01A_BLACK);
      display.print("CONNECTED   ");
    } else {
      display.setTextColor(GC9A01A_RED, GC9A01A_BLACK);
      display.print("DISCONNECTED");
    }
  }

  if (!initialized || currentDriveMode != prevDriveMode) {
    prevDriveMode = currentDriveMode;
    display.setCursor(200, 105);
    if (currentDriveMode == 10) {
      display.setTextColor(GC9A01A_GREEN, GC9A01A_BLACK);
      display.print("MANUAL    ");
    } else if (currentDriveMode == 11) {
      display.setTextColor(GC9A01A_YELLOW, GC9A01A_BLACK);
      display.print("AUTONOMOUS");
    } else {
      display.setTextColor(GC9A01A_RED, GC9A01A_BLACK);
      display.print("UNKNOWN   ");
    }
  }

  if (!initialized || currentPanAngle != prevPanAngle) {
    prevPanAngle = currentPanAngle;
    display.setTextColor(GC9A01A_WHITE, GC9A01A_BLACK);
    display.setCursor(200, 135);
    display.print(currentPanAngle);
    display.print(" deg   ");
  }

  if (!initialized || currentTiltAngle != prevTiltAngle) {
    prevTiltAngle = currentTiltAngle;
    display.setTextColor(GC9A01A_WHITE, GC9A01A_BLACK);
    display.setCursor(200, 165);
    display.print(currentTiltAngle);
    display.print(" deg   ");
  }

  uint8_t displaySats = currentGPS.fix ? currentGPS.satellites : (uint8_t)gps.satellites.value();
  bool gpsChanged = !initialized || (currentGPS.fix != prevGpsFix) || (displaySats != prevSats) || (currentGPS.fix && (currentGPS.latitude != prevLat || currentGPS.longitude != prevLon));

  if (gpsChanged) {
    prevGpsFix = currentGPS.fix;
    prevSats = displaySats;
    prevLat = currentGPS.latitude;
    prevLon = currentGPS.longitude;

    if (currentGPS.fix) {
      display.setTextColor(GC9A01A_CYAN, GC9A01A_BLACK);
      display.setCursor(150, 210);
      display.print(currentGPS.latitude, 6);
      display.print("  ");
      display.setCursor(150, 240);
      display.print(currentGPS.longitude, 6);
      display.print("  ");
      display.setTextColor(GC9A01A_GREEN, GC9A01A_BLACK);
      display.setCursor(150, 270);
      display.print(currentGPS.satellites);
      display.print(" (3D FIX) ");
    } else {
      display.setTextColor(GC9A01A_YELLOW, GC9A01A_BLACK);
      display.setCursor(150, 210);
      display.print("SEARCHING...  ");
      display.setCursor(150, 240);
      display.print("SEARCHING...  ");
      display.setCursor(150, 270);
      display.print(displaySats);
      display.print(" (NO LOCK)  ");
    }
  }

  if (!initialized || currentHeading != prevHeading) {
    prevHeading = currentHeading;
    display.setTextColor(GC9A01A_MAGENTA, GC9A01A_BLACK);
    display.setCursor(150, 300);
    display.print(currentHeading);
    display.print(" deg   ");
  }

  if (!initialized || imuRoll != prevRoll) {
    prevRoll = imuRoll;
    display.setTextColor(GC9A01A_MAGENTA, GC9A01A_BLACK);
    display.setCursor(150, 330);
    display.print(imuRoll, 1);
    display.print(" deg   ");
  }

  if (!initialized || imuPitch != prevPitch) {
    prevPitch = imuPitch;
    display.setTextColor(GC9A01A_MAGENTA, GC9A01A_BLACK);
    display.setCursor(150, 355);
    display.print(imuPitch, 1);
    display.print(" deg   ");
  }

  if (!initialized || piCommand != prevPiCommand) {
    prevPiCommand = piCommand;
    String shownCmd = (piCommand.length() > 15) ? piCommand.substring(0, 15) : piCommand;
    display.setCursor(555, 75);
    display.setTextColor(GC9A01A_CYAN, GC9A01A_BLACK);
    display.print(shownCmd);
    for (size_t i = shownCmd.length(); i < 15; i++) {
      display.print(" ");
    }
  }

  if (!initialized || piStatus != prevPiStatus) {
    prevPiStatus = piStatus;
    String shownStatus = (piStatus.length() > 15) ? piStatus.substring(0, 15) : piStatus;
    display.setCursor(555, 110);
    display.setTextColor(GC9A01A_MAGENTA, GC9A01A_BLACK);
    display.print(shownStatus);
    for (size_t i = shownStatus.length(); i < 15; i++) {
      display.print(" ");
    }
  }

  int holdTenths = 0;
  if (avoidState == AVOID_HOLD) {
    unsigned long elapsed = millis() - avoidStateStart;
    unsigned long remainingMs = (elapsed < HOLD_DURATION_MS) ? (HOLD_DURATION_MS - elapsed) : 0;
    holdTenths = (int)((remainingMs + 99) / 100);
  }

  bool avoidChanged = !initialized || (avoidState != prevAvoidState) || (avoidRetryCount != prevAvoidRetryCount) || (avoidState == AVOID_HOLD && holdTenths != prevHoldTenths);

  if (avoidChanged) {
    prevAvoidState = avoidState;
    prevAvoidRetryCount = avoidRetryCount;
    prevHoldTenths = holdTenths;

    display.setCursor(555, 145);
    if (avoidState == AVOID_HOLD) {
      display.setTextColor(GC9A01A_RED, GC9A01A_BLACK);
      display.print("HOLD ");
      display.print(holdTenths / 10);
      display.print(".");
      display.print(holdTenths % 10);
      display.print("s R");
      display.print(avoidRetryCount);
      display.print("/");
      display.print(MAX_AVOID_RETRIES);
      display.print("   ");
    } else {
      if (avoidState == AVOID_BACKUP) {
        display.setTextColor(GC9A01A_YELLOW, GC9A01A_BLACK);
        display.print("BACKUP ");
      } else if (avoidState == AVOID_TURN) {
        display.setTextColor(GC9A01A_MAGENTA, GC9A01A_BLACK);
        display.print("TURN   ");
      } else if (avoidState == AVOID_PROBE) {
        display.setTextColor(GC9A01A_CYAN, GC9A01A_BLACK);
        display.print("PROBE  ");
      } else {
        display.setTextColor(GC9A01A_GREEN, GC9A01A_BLACK);
        display.print("NONE   ");
      }
      display.setTextColor(GC9A01A_WHITE, GC9A01A_BLACK);
      display.print("R");
      display.print(avoidRetryCount);
      display.print("/");
      display.print(MAX_AVOID_RETRIES);
      display.print("      ");
    }
  }

  if (!initialized || ObstacleFront != prevObsFront) {
    prevObsFront = ObstacleFront;
    display.setCursor(495, 180);
    display.setTextColor(ObstacleFront ? GC9A01A_RED : GC9A01A_GREEN, GC9A01A_BLACK);
    display.print(ObstacleFront ? "HIT  " : "CLEAR");
  }

  if (!initialized || ObstacleBack != prevObsBack) {
    prevObsBack = ObstacleBack;
    display.setCursor(665, 180);
    display.setTextColor(ObstacleBack ? GC9A01A_RED : GC9A01A_GREEN, GC9A01A_BLACK);
    display.print(ObstacleBack ? "HIT  " : "CLEAR");
  }

  if (!initialized || ObstacleLeft != prevObsLeft) {
    prevObsLeft = ObstacleLeft;
    display.setCursor(495, 215);
    display.setTextColor(ObstacleLeft ? GC9A01A_RED : GC9A01A_GREEN, GC9A01A_BLACK);
    display.print(ObstacleLeft ? "HIT  " : "CLEAR");
  }

  if (!initialized || ObstacleRight != prevObsRight) {
    prevObsRight = ObstacleRight;
    display.setCursor(665, 215);
    display.setTextColor(ObstacleRight ? GC9A01A_RED : GC9A01A_GREEN, GC9A01A_BLACK);
    display.print(ObstacleRight ? "HIT  " : "CLEAR");
  }

  if (!initialized || uartStatusMessage != prevUartStatus) {
    prevUartStatus = uartStatusMessage;
    String shownUart = (uartStatusMessage.length() > 44) ? uartStatusMessage.substring(0, 44) : uartStatusMessage;
    display.fillRect(45, 400, 715, 30, GC9A01A_BLACK);
    display.setCursor(50, 402);
    display.setTextSize(2);
    display.setTextColor(GC9A01A_WHITE, GC9A01A_BLACK);
    display.print("UART STATUS: ");
    display.print(shownUart);
  }

  initialized = true;
}

// -------------------------------------------------------------
// SENSORS & SERIAL PARSERS
// -------------------------------------------------------------
void parseGPS() {
  while (Serial1.available() > 0) {
    gps.encode(Serial1.read());
  }
  currentGPS.satellites = gps.satellites.value();
  if (gps.location.isValid()) {
    currentGPS.latitude = gps.location.lat();
    currentGPS.longitude = gps.location.lng();
    currentGPS.fix = true;
  } else {
    currentGPS.fix = false;
  }
}

void parseCompass() {
  if (millis() - lastCompassScan >= 100) { 
    lastCompassScan = millis();
    
    int16_t x, y, z;
    if (compass.getRawMagnetic(&x, &y, &z)) {
      float calibrated_x = (float)(x - x_offset);
      float calibrated_y = (float)(y - y_offset);

      if (calibrated_x != 0 || calibrated_y != 0) {
        float calcHeading = atan2(-calibrated_y, calibrated_x) * 180.0 / PI;
        if (calcHeading < 0) {
          calcHeading += 360.0;
        }
        currentHeading = (int)calcHeading;
      }
    }
  }
}

void parseIMU() {
  if (millis() - lastImuScan >= 50) { 
    lastImuScan = millis();
    Wire.beginTransmission(0x68);
    Wire.write(0x3B);
    byte writeErr = Wire.endTransmission(true);

    if (writeErr == 0) {
      byte bytesReceived = Wire.requestFrom(0x68, 6, true);
      if (bytesReceived == 6) {
        int16_t ax = (int16_t)(Wire.read() << 8 | Wire.read());
        int16_t ay = (int16_t)(Wire.read() << 8 | Wire.read());
        int16_t az = (int16_t)(Wire.read() << 8 | Wire.read());

        imuRoll  = atan2(-ay, sqrt((long)ax * ax + (long)az * az)) * 180.0 / PI;
        imuPitch = atan2(ax, sqrt((long)ay * ay + (long)az * az)) * 180.0 / PI;
      }
    }
  }
}

void parsePiSerial() {
  while (Serial.available() > 0) {
    lastPiPacketReceived = millis();
    isConnected = true;
    uint8_t header = Serial.peek();

    if (header == 0xFF) {
      Serial.read();
      lastPiPacketReceived = millis();
      piEmergencyStop = true;
      piCommand = "EMERGENCY";
      uartStatusMessage = "PKT: 0xFF (Emergency Stop)";
      resetAvoidance();
      move_stop();
    } 
    else if (header == 0x01) {
      if (Serial.available() < 3) return;

      Serial.read();
      lastPiPacketReceived = millis();
      piEmergencyStop = false;
      piStatus = "TRACKING";
      piCommand = "TRACKING";
      uartStatusMessage = "PKT: 0x01 (Tracking Data)";

      targetSteeringError = Serial.read() - 100;
      targetBaseSpeed = Serial.read();
    }
    else if (header == 0x02) {
      if (Serial.available() < 5) return;

      Serial.read();
      lastPiPacketReceived = millis();
      uartStatusMessage = "PKT: 0x02 (Pan/Tilt + Track)";

      uint8_t rawPanByte = Serial.read();
      uint8_t rawTiltByte = Serial.read();
      uint8_t rawErrorByte = Serial.read();
      uint8_t rawSpeedByte = Serial.read();

      currentPanAngle = constrain(rawPanByte, 30, 240);
      currentTiltAngle = constrain(rawTiltByte, 0, 180);
      moveServo(panServo, currentPanAngle, 270);
      moveServo(tiltServo, currentTiltAngle, 180);

      piEmergencyStop = false;
      piStatus = "TRACKING";
      piCommand = "TRACKING";
      targetSteeringError = rawErrorByte - 100;
      targetBaseSpeed = rawSpeedByte;
    }
    else if (header == 0x03) {
      Serial.read();
      uartStatusMessage = "PKT: 0x03 (Text Cmd)";
      String textCmd = Serial.readStringUntil('\n');
      textCmd.trim();
      processTextCommand(textCmd);
    }
    else if (header == 0x04) {
      Serial.read();
      lastPiPacketReceived = millis();
      uartStatusMessage = "PKT: 0x04 (Fall Detected)";
      digitalWrite(BUZZER_PIN, HIGH);
      piCommand = "ALARM";
      piStatus = "BUZZER_ACTIVE";
    }
    else if (header == 0x05) {
      Serial.read();
      lastPiPacketReceived = millis();
      uartStatusMessage = "PKT: 0x05 (Fall Cleared)";
      digitalWrite(BUZZER_PIN, LOW);
    }
    else {
      String textCmd = Serial.readStringUntil('\n');
      textCmd.trim();
      if (textCmd.length() > 0) {
        processTextCommand(textCmd);
      } else {
        Serial.read();
      }
    }
  }
}

void processTextCommand(String textCmd) {
  textCmd.toUpperCase();
  lastPiPacketReceived = millis();

  if (textCmd.startsWith("MODE:")) {
    String modeStr = textCmd.substring(5);
    resetAvoidance();
    if (modeStr == "MANUAL") {
      currentDriveMode = 10;
      piCommand = "MANUAL";
    } else if (modeStr == "AUTONOMOUS") {
      currentDriveMode = 11;
      piCommand = "IDLE";
    }
    return;
  }

  if (textCmd.startsWith("A")) {
    String cmd = textCmd.substring(2);
    piCommand = cmd;
    piStatus = "MANUAL";
    if (cmd != "TRACKING") {
      resetAvoidance();
    }

    if (currentDriveMode == 10) {
      if (cmd == "FORWARD") move_forward();
      else if (cmd == "BACKWARD") move_backward();
      else if (cmd == "STOP") move_stop();
      else if (cmd == "LEFT") move_left();
      else if (cmd == "RIGHT") move_right();
    }
    return;
  }

  if (textCmd.startsWith("D:")) {
    piCommand = "JOYSTICK";
    piStatus = "MANUAL";
    resetAvoidance();

    if (currentDriveMode == 10) {
      int commaIndex = textCmd.indexOf(',');
      if (commaIndex != -1) {
        joystickAngle = textCmd.substring(2, commaIndex).toInt();
        joystickForce = textCmd.substring(commaIndex + 1).toInt();
      }
    }
    return;
  }

  int colonIndex = textCmd.indexOf(':');
  String cmd = (colonIndex != -1) ? textCmd.substring(colonIndex + 1) : textCmd;
  piCommand = cmd;
  if (cmd != "TRACKING") {
    resetAvoidance();
  }

  if (currentDriveMode == 10) {
    if (cmd == "FORWARD") move_forward();
    else if (cmd == "BACKWARD") move_backward();
    else if (cmd == "STOP") move_stop();
    else if (cmd == "LEFT") move_left();
    else if (cmd == "RIGHT") move_right();
  }
}

// -------------------------------------------------------------
// SETUP
// -------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  Serial.setTimeout(20);
  Serial1.begin(9600);    

  panServo.attach(Pan, 500, 2500);
  tiltServo.attach(Tilt, 500, 2500);
  moveServo(panServo, 135, 270);
  moveServo(tiltServo, 95, 180);

  Wire.begin();
  Wire.setClock(100000); 
  delay(200); 
  
  // Initialize MPU6050
  Wire.beginTransmission(0x68);
  Wire.write(0x6B); Wire.write(0x00); Wire.endTransmission(true);
  delay(50); 

  // Initialize QMC5883P Compass
  if (!compass.begin()) {
    Serial.println("Failed to find QMC5883P chip");
  } else {
    compass.setMode(QMC5883P_MODE_NORMAL);
    compass.setODR(QMC5883P_ODR_50HZ);
    compass.setOSR(QMC5883P_OSR_4);
    compass.setRange(QMC5883P_RANGE_8G);
  }

  pinMode(R_EN, OUTPUT); pinMode(L_EN, OUTPUT);
  pinMode(R_RPWM, OUTPUT); pinMode(R_LPWM, OUTPUT);
  pinMode(L_RPWM, OUTPUT); pinMode(L_LPWM, OUTPUT);
  pinMode(LED_INDICATOR, OUTPUT);

  pinMode(TRIG_F, OUTPUT); pinMode(ECHO_F, INPUT);
  pinMode(TRIG_L, OUTPUT); pinMode(ECHO_L, INPUT);
  pinMode(TRIG_R, OUTPUT); pinMode(ECHO_R, INPUT);
  pinMode(TRIG_B, OUTPUT); pinMode(ECHO_B, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  move_stop();

  display.begin();
  display.setRotation(1); 

  setupUI();
  updateUI();
}

// -------------------------------------------------------------
// MAIN LOOP
// -------------------------------------------------------------
void loop() {
  parsePiSerial();
  parseGPS();
  parseCompass();
  parseIMU();

  if (millis() - lastFlaskGpsSend >= 1000) {
    lastFlaskGpsSend = millis();

    float sendLat = fallbackLat;
    float sendLon = fallbackLon;

    if (currentGPS.fix) {
      fallbackLat = currentGPS.latitude;
      fallbackLon = currentGPS.longitude;
      sendLat = fallbackLat;
      sendLon = fallbackLon;
      fixStatus = 1;
    }
    Serial.print("G:");
    Serial.print(sendLat, 6);
    Serial.print(",");
    Serial.print(sendLon, 6);
    Serial.print(",");
    Serial.print(currentHeading);
    Serial.print(",");
    Serial.print(imuRoll, 1);
    Serial.print(",");
    Serial.print(imuPitch, 1);
    Serial.print(",");
    Serial.println(fixStatus);
  }

  if (millis() - lastPiPacketReceived > LINK_TIMEOUT) {
    if (isConnected) {
      isConnected = false;
      digitalWrite(LED_INDICATOR, LOW);      
    }
    if (piCommand != "IDLE" && piCommand != "DISCONNECTED") {
      piCommand = "IDLE";
      piStatus = "NONE";
      resetAvoidance();
      move_stop();
    }
  } else {
    digitalWrite(LED_INDICATOR, HIGH);
  }

  if (millis() - lastSensorScan >= 30) {
    lastSensorScan = millis();
    switch (sensorIndex) {
      case 0: ObstacleFront = getSensorDistance(TRIG_F, ECHO_F); sensorIndex = 1; break;
      case 1: ObstacleBack  = getSensorDistance(TRIG_B, ECHO_B); sensorIndex = 2; break;
      case 2: ObstacleLeft  = getSensorDistance(TRIG_L, ECHO_L); sensorIndex = 3; break;
      case 3: ObstacleRight = getSensorDistance(TRIG_R, ECHO_R); sensorIndex = 0; break;
    }
  }

  bool activeJoystick = (currentDriveMode == 10 && piCommand == "JOYSTICK" && joystickForce > 0);
  bool isMovingForward = (piCommand == "FORWARD") || (currentDriveMode == 11 && piCommand == "TRACKING") || (activeJoystick && joystickAngle >= 45 && joystickAngle < 135);
  bool isReversing = (piCommand == "BACKWARD") || (activeJoystick && joystickAngle >= 225 && joystickAngle < 315);
  bool isTurningLeft = (piCommand == "LEFT") || (activeJoystick && joystickAngle >= 135 && joystickAngle < 225);
  bool isTurningRight = (piCommand == "RIGHT") || (activeJoystick && (joystickAngle >= 315 || joystickAngle < 45));
  bool obstacleBlocked = (isMovingForward && ObstacleFront == 1) || (isReversing && ObstacleBack == 1) || (isTurningLeft && ObstacleLeft == 1) || (isTurningRight && ObstacleRight == 1);

  if (currentDriveMode == 11) { 
    if (piEmergencyStop) {
      resetAvoidance();
      move_stop();
    }
    else if (piCommand == "TRACKING") {
      if (avoidState == AVOID_NONE && ObstacleFront == 1) {
        if (avoidRetryCount >= MAX_AVOID_RETRIES) {
          avoidState = AVOID_HOLD;
          avoidStateStart = millis();
          frontClearSince = 0;
          move_stop();
        } else {
          avoidRetryCount++;
          if (ObstacleBack == 0) {
            avoidState = AVOID_BACKUP;
            avoidStateStart = millis();
            move_backward(AVOID_BACKUP_SPEED);
          } else {
            avoidState = AVOID_TURN;
            avoidStateStart = millis();
            avoidTurnDir = (ObstacleLeft == 1 || targetSteeringError > 0) ? 1 : -1;
          }
        }
      }
      else if (avoidState == AVOID_BACKUP) {
        if (ObstacleBack == 1 || millis() - avoidStateStart >= AVOID_BACKUP_MS) {
          avoidState = AVOID_TURN;
          avoidStateStart = millis();
          avoidTurnDir = (ObstacleLeft == 1 || targetSteeringError > 0) ? 1 : -1;
        } else {
          move_backward(AVOID_BACKUP_SPEED);
        }
      }
      else if (avoidState == AVOID_TURN) {
        bool turnBlocked = (avoidTurnDir < 0 && ObstacleLeft == 1) || (avoidTurnDir > 0 && ObstacleRight == 1);
        bool turnTimedOut = (millis() - avoidStateStart >= AVOID_TURN_MS);

        if (turnBlocked || turnTimedOut) {
          move_stop();
          if (ObstacleFront == 0 && !turnBlocked) {
            avoidState = AVOID_PROBE;
            avoidStateStart = millis();
            move_forward(AVOID_PROBE_SPEED);
          } else {
            if (avoidRetryCount >= MAX_AVOID_RETRIES) {
              avoidState = AVOID_HOLD;
              avoidStateStart = millis();
              frontClearSince = 0;
            } else {
              avoidRetryCount++;
              avoidTurnDir = -avoidTurnDir;
              avoidStateStart = millis();
            }
          }
        } else {
          if (avoidTurnDir < 0) turn_spot_left(AVOID_TURN_SPEED);
          else turn_spot_right(AVOID_TURN_SPEED);
        }
      }
      else if (avoidState == AVOID_PROBE) {
        if (ObstacleFront == 1) {
          move_stop();
          if (avoidRetryCount >= MAX_AVOID_RETRIES) {
            avoidState = AVOID_HOLD;
            avoidStateStart = millis();
            frontClearSince = 0;
          } else {
            avoidRetryCount++;
            if (ObstacleBack == 0) {
              avoidState = AVOID_BACKUP;
              avoidStateStart = millis();
            } else {
              avoidState = AVOID_TURN;
              avoidStateStart = millis();
              avoidTurnDir = (ObstacleLeft == 1 || targetSteeringError > 0) ? 1 : -1;
            }
          }
        } else if (millis() - avoidStateStart >= AVOID_PROBE_MS) {
          move_stop();
          resetAvoidance();
        } else {
          move_forward(AVOID_PROBE_SPEED);
        }
      }
      else if (avoidState == AVOID_HOLD) {
        move_stop();
        unsigned long now = millis();

        if (ObstacleFront == 0) {
          if (frontClearSince == 0) {
            frontClearSince = now;
          }
        } else {
          frontClearSince = 0;
        }

        bool debouncedClear = (frontClearSince != 0) && (now - frontClearSince >= HOLD_CLEAR_DEBOUNCE_MS);
        bool holdExpired = (now - avoidStateStart >= HOLD_DURATION_MS);

        if (debouncedClear || holdExpired) {
          resetAvoidance();
        }
      }
      else if (avoidState == AVOID_NONE) {
        int steer = targetSteeringError;
        if (steer > 0 && ObstacleRight == 1) {
          steer = 0;
        } else if (steer < 0 && ObstacleLeft == 1) {
          steer = 0;
        }

        int leftSpeed = constrain(targetBaseSpeed + steer, -255, 255);
        int rightSpeed = constrain(targetBaseSpeed - steer, -255, 255);
        TrackingSpeed(leftSpeed, rightSpeed);
      }
    }
    else {
      resetAvoidance();
      if (obstacleBlocked) {
        move_stop();
      }
      else if (piCommand == "FORWARD") {
        move_forward();
      }
      else if (piCommand == "BACKWARD") {
        move_backward();
      }
      else if (piCommand == "LEFT") {
        move_left();
      }
      else if (piCommand == "RIGHT") {
        move_right();
      }
      else if (piCommand == "STOP" || piCommand == "IDLE") {
        move_stop();
      }
      else {
        move_stop();
      }
    }
  } 
  else if (currentDriveMode == 10) {
    resetAvoidance();
    if (piEmergencyStop || obstacleBlocked) {
      move_stop();
    }
    else if (piCommand == "FORWARD") {
      move_forward();
    }
    else if (piCommand == "BACKWARD") {
      move_backward();
    }
    else if (piCommand == "LEFT") {
      move_left();
    }
    else if (piCommand == "RIGHT") {
      move_right();
    }
    else if (piCommand == "JOYSTICK") {
      if (joystickForce == 0) {
        move_stop();  
      } else {
        int angle = joystickAngle;
        int force = joystickForce;

        if (angle >= 45 && angle < 135) {
          move_forward(map(force, 0, 100, 100, 200));
        } else if (angle >= 225 && angle < 315) {
          move_backward(map(force, 0, 100, 100, 200));
        } else if (angle >= 135 && angle < 225) {
          move_left(map(force, 0, 100, 100, 200), map(force, 0, 100, 100, 200));
        } else {
          move_right(map(force, 0, 100, 100, 200), map(force, 0, 100, 100, 200));
        }
      }
    }
    else if (piCommand == "STOP" || piCommand == "IDLE") {
      move_stop();
    }
    else {
      move_stop();
    }
  } else {
    resetAvoidance();
    move_stop();
  }
    
  if (millis() - lastUIUpdate >= 200) {
    lastUIUpdate = millis();
    updateUI();
  }
}