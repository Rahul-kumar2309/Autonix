/*
 * Autonix - Cyber-Physical Rescue System
 * Final Production Firmware v3.0 [Remote Control + Sensor Fusion + Obstacle Avoidance]
 * Upgraded with WiFi Reverse-Telemetry + Fixed Manual Drive + Ultrasonic + Servo
 * Majoring in IoT and Embedded Systems Architecture
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>   // Install via: Arduino IDE > Library Manager > "ArduinoJson" by Benoit Blanchon

// --- WiFi CONFIGURATION ---
const char* ssid      = "OnePlus";
const char* password  = "password";
const char* serverUrl = "http://10.31.25....:5000/api/telemetry";

// --- PIN CONFIGURATION ---
// L298N Motor Driver Pins
#define IN1 18
#define IN2 19
#define IN3 16
#define IN4 17
#define ENA 5
#define ENB 4

// --- MOTOR CONFIGURATION & POLARITY CALIBRATION ---
// If your motors drive in reverse or turn the wrong way, swap these values.
#define MOTOR_A_FWD_1 HIGH
#define MOTOR_A_FWD_2 LOW
#define MOTOR_B_FWD_1 HIGH
#define MOTOR_B_FWD_2 LOW

// 5-Channel Flame Sensor Array (Digital)
#define FLAME_LEFT_EXTREME  10
#define FLAME_LEFT_SLIGHT   11
#define FLAME_CENTER        12
#define FLAME_RIGHT_SLIGHT  13
#define FLAME_RIGHT_EXTREME 14

// Analog Sensors Input
#define FLAME_ANALOG_CENTER 15  // Fire Proximity/Braking
#define MQ6_ANALOG_PIN      6   // Smoke/Gas Awake Trigger (Via Safe Voltage Divider)

// Ultrasonic Sensor (Obstacle Avoidance Only)
#define TRIG_PIN 8
#define ECHO_PIN 9

// Actuators & Weapon Systems
#define SERVO_PIN           7
#define ACOUSTIC_WEAPON_PIN 2   // Relay pin for Sound-wave Extinguisher

// --- SYSTEM THRESHOLDS ---
const int   FIRE_SLOW_THRESHOLD    = 3000;  // ~25cm from fire (slow down)
const int   FIRE_STOP_THRESHOLD    = 3900;  // ~15cm from fire (dead stop & extinguish)
const int   GAS_WAKE_THRESHOLD     = 1200;  // Threshold to wake up from Sleep Mode
const int   WALL_OBSTACLE_DISTANCE = 20;    // Stop if wall closer than 20 cm

// --- SPEED CONSTANTS ---
// BUG FIX: ENA/ENB must always be set BEFORE direction pins.
// stopMotors() sets them to 0, so the next move must re-set them.
const int SPEED_MANUAL  = 180;  // Manual remote drive speed (0-255)
const int SPEED_FAST    = 140;  // Autonomous fast chase speed
const int SPEED_MED     = 125;  // Autonomous turning speed
const int SPEED_SLOW    = 90;   // Autonomous slow approach speed

// --- LEDC PWM (motor speed — must be attached BEFORE servo.attach()) ---
// ESP32Servo allocates LEDC channels starting from 0; we attach ENA and ENB first so
// the servo library is forced to use channels 2+ and there is no conflict.
#define PWM_FREQ       5000   // 5 kHz — within L298N operating range
#define PWM_RESOLUTION 8      // 8-bit (0-255 speed range)

// --- GLOBAL VARIABLES ---
int   servoAngle    = 90;
int   sweepStep     = 5;

unsigned long lastSleepLogTime  = 0;
unsigned long lastServoTime     = 0;     // BUG FIX: Non-blocking servo sweep timer
const unsigned long telemetryInterval = 300;   // Send telemetry every 300ms
const unsigned long servoSweepInterval = 20;   // Sweep servo step every 20ms (non-blocking)

// Non-blocking Extinguisher state
bool          isExtinguishing     = false;
unsigned long extinguishStartTime = 0;
const unsigned long EXTINGUISH_DURATION = 5000; // 5 seconds

// --- REVERSE TELEMETRY: ROVER CONTROL STATE ---
volatile bool   activeCamFireDetected = false;
volatile int    fireDirection = 0;
String          sharedMode = "auto";
String          activeManualCommand = "STOP";

// Shared sensor data (protected by telemetryMutex)
float sharedWallDistance  = 400.0;
int   sharedFireIntensity = 0;
int   sharedGasLevel      = 0;
bool  sharedFireVisible   = false;
bool  sharedSmokeDetected = false;
int   sharedFlameL2       = 0;
int   sharedFlameL1       = 0;
int   sharedFlameC        = 0;
int   sharedFlameR1       = 0;
int   sharedFlameR2       = 0;

SemaphoreHandle_t telemetryMutex;

// --- FORWARD DECLARATIONS ---
void moveForward();
void moveBackward();
void turnLeft();
void turnRight();
void stopMotors();
void setSpeed(int speed);
float getUltrasonicDistance();
int   getStableFireIntensity();
void  sweepRadarLogic();
void  writeServo(int angle);
void  telemetryTask(void *pvParameters);
void  setup_wifi();

// =============================================================================
void setup() {
  Serial.begin(115200);

  // Motor Outputs
  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  pinMode(ENA, OUTPUT); pinMode(ENB, OUTPUT);
  stopMotors(); // Safe initial state

  // Sensor Inputs
  pinMode(FLAME_LEFT_EXTREME,  INPUT);
  pinMode(FLAME_LEFT_SLIGHT,   INPUT);
  pinMode(FLAME_CENTER,        INPUT);
  pinMode(FLAME_RIGHT_SLIGHT,  INPUT);
  pinMode(FLAME_RIGHT_EXTREME, INPUT);
  pinMode(FLAME_ANALOG_CENTER, INPUT);
  pinMode(MQ6_ANALOG_PIN,      INPUT);

  // Ultrasonic Pins
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  digitalWrite(TRIG_PIN, LOW);  // Ensure clean initial state

  // Weapon Output
  pinMode(ACOUSTIC_WEAPON_PIN, OUTPUT);
  digitalWrite(ACOUSTIC_WEAPON_PIN, LOW); // Safe state

  // Motor Speed PWM via LEDC — attach BEFORE servo so channels 0-1 are pre-claimed
  ledcAttach(ENA, PWM_FREQ, PWM_RESOLUTION);
  ledcAttach(ENB, PWM_FREQ, PWM_RESOLUTION);
  ledcWrite(ENA, 0);   // Safe initial state
  ledcWrite(ENB, 0);

  // Servo Setup (using direct LEDC at 50Hz and 16-bit resolution to prevent library/channel conflicts)
  ledcAttach(SERVO_PIN, 50, 16);
  writeServo(90);
  delay(500); // Allow servo to reach center position

  // Initialize Wi-Fi Connection
  setup_wifi();

  // Initialize Mutex
  telemetryMutex = xSemaphoreCreateMutex();

  // Start background telemetry task on Core 0
  xTaskCreatePinnedToCore(
    telemetryTask,
    "TelemetryTask",
    8192,
    NULL,
    1,
    NULL,
    0
  );

  Serial.println("Autonix V3.0: Full Cyber-Physical System Online...");
  delay(1000);
}

// =============================================================================
void loop() {
  // ── 1. SENSOR INGESTION ───────────────────────────────────────────────────
  int L2 = !digitalRead(FLAME_LEFT_EXTREME);
  int L1 = !digitalRead(FLAME_LEFT_SLIGHT);
  int C  = !digitalRead(FLAME_CENTER);
  int R1 = !digitalRead(FLAME_RIGHT_SLIGHT);
  int R2 = !digitalRead(FLAME_RIGHT_EXTREME);

  int   gasLevel      = analogRead(MQ6_ANALOG_PIN);
  float wallDistance  = getUltrasonicDistance();
  int   fireIntensity = getStableFireIntensity();

  bool fireVisible   = (L2 == 1 || L1 == 1 || C == 1 || R1 == 1 || R2 == 1);
  bool smokeDetected = (gasLevel > GAS_WAKE_THRESHOLD);
  bool pathBlocked   = (wallDistance < WALL_OBSTACLE_DISTANCE);

  // Update shared sensor data under mutex for background telemetry task
  if (xSemaphoreTake(telemetryMutex, 0) == pdTRUE) {
    sharedWallDistance  = wallDistance;
    sharedFireIntensity = fireIntensity;
    sharedGasLevel      = gasLevel;
    sharedFireVisible   = fireVisible;
    sharedSmokeDetected = smokeDetected;
    sharedFlameL2       = L2;
    sharedFlameL1       = L1;
    sharedFlameC        = C;
    sharedFlameR1       = R1;
    sharedFlameR2       = R2;
    xSemaphoreGive(telemetryMutex);
  }

  // ── 2. SERIAL TELEMETRY ───────────────────────────────────────────────────
  Serial.print("Dist:"); Serial.print(wallDistance);
  Serial.print(",Fire:"); Serial.print(fireIntensity);
  Serial.print(",Gas:"); Serial.println(gasLevel);

  // ── 3. READ SHIFTED CONTROL STATE FROM BACKGROUND TASK ────────────────────
  static String sharedModeLocal = "auto";
  static String currentCommand = "STOP";
  if (xSemaphoreTake(telemetryMutex, pdMS_TO_TICKS(10)) == pdTRUE) {
    sharedModeLocal = sharedMode;
    currentCommand = activeManualCommand;
    xSemaphoreGive(telemetryMutex);
  }

  // ── 4. MANUAL OVERRIDE GATE ───────────────────────────────────────────────
  if (sharedModeLocal == "manual") {
    // Disengage extinguishing state if switching to manual control
    if (isExtinguishing) {
      isExtinguishing = false;
      digitalWrite(ACOUSTIC_WEAPON_PIN, LOW);
    }

    Serial.print("[MANUAL] Executing command: ");
    Serial.println(currentCommand);

    setSpeed(SPEED_MANUAL);

    if      (currentCommand == "FORWARD"  || currentCommand == "UP")   { moveForward();  }
    else if (currentCommand == "BACKWARD" || currentCommand == "DOWN") { moveBackward(); }
    else if (currentCommand == "LEFT")                                 { turnLeft();     }
    else if (currentCommand == "RIGHT")                                { turnRight();    }
    else                                                               { stopMotors();   }

    // Servo continues to sweep in manual mode (non-blocking timer)
    if (millis() - lastServoTime >= servoSweepInterval) {
      lastServoTime = millis();
      sweepRadarLogic();
    }

    delay(20); // Tiny yield — keeps loop responsive without blocking
    return;    // Skip autonomous FSM
  }

  // ── 5. AUTONOMOUS FSM (YOLO Fire Ingestion + Sensor Fusion System) ─────────
  if (sharedModeLocal == "auto" && (activeCamFireDetected == true || fireVisible == true)) {
    // Wake up: Lock radar straight on fire target and approach
    writeServo(90);

    // The Ultimate Override (Flame Sensor Braking)
    if (isExtinguishing) {
      if (millis() - extinguishStartTime >= EXTINGUISH_DURATION) {
        isExtinguishing = false;
        digitalWrite(ACOUSTIC_WEAPON_PIN, LOW);
      } else {
        stopMotors();
        digitalWrite(ACOUSTIC_WEAPON_PIN, HIGH);
      }
    } 
    else if (fireIntensity >= FIRE_STOP_THRESHOLD) {
      Serial.print("FIRE CONFIRMED: Heat threshold reached (");
      Serial.print(fireIntensity);
      Serial.println(")! Extinguishing fire.");
      isExtinguishing = true;
      extinguishStartTime = millis();
      stopMotors();
      digitalWrite(ACOUSTIC_WEAPON_PIN, HIGH);
    } 
    // Ultrasonic Safety
    else if (wallDistance <= WALL_OBSTACLE_DISTANCE) {
      Serial.print("PROXIMITY HALT: Path blocked by wall (");
      Serial.print(wallDistance);
      Serial.println(" cm). Holding position.");
      stopMotors();
      digitalWrite(ACOUSTIC_WEAPON_PIN, LOW);
    } 
    // Track and drive towards the fire
    else {
      int localFireDirection = 0;
      if (activeCamFireDetected) {
        localFireDirection = fireDirection;
      } else {
        // Fallback: Onboard digital flame sensors direction mapping
        if (C == 1) {
          localFireDirection = 0;
        } else if (L1 == 1 || L2 == 1) {
          localFireDirection = -1;
        } else if (R1 == 1 || R2 == 1) {
          localFireDirection = 1;
        } else {
          localFireDirection = 0;
        }
      }

      Serial.print("TARGET ACTIVE: Tracking fire target, direction = ");
      Serial.println(localFireDirection);
      digitalWrite(ACOUSTIC_WEAPON_PIN, LOW);
      setSpeed(SPEED_FAST);

      if (localFireDirection == 0) {
        moveForward();
      } else if (localFireDirection == -1) {
        turnLeft();
      } else if (localFireDirection == 1) {
        turnRight();
      } else {
        stopMotors();
      }
    }
  } else {
    // Ensure extinguisher is off if we go out of target mode
    if (isExtinguishing) {
      isExtinguishing = false;
      digitalWrite(ACOUSTIC_WEAPON_PIN, LOW);
    }

    // SLEEP MODE — motors stopped, radar sweeps for scanning
    stopMotors();
    digitalWrite(ACOUSTIC_WEAPON_PIN, LOW); // Ensure weapon is off
    if (millis() - lastServoTime >= servoSweepInterval) {
      lastServoTime = millis();
      sweepRadarLogic();
    }
    if (millis() - lastSleepLogTime > 2000) {
      Serial.println("SYSTEM: Sleep Mode active. Environment normal.");
      lastSleepLogTime = millis();
    }
  }

  delay(20);
}

// =============================================================================
// HARDWARE UTILITY FUNCTIONS
// =============================================================================

// BUG FIX: Speed helper — sets ENA & ENB together before any direction call.
// This ensures motors are never stuck at 0 speed after stopMotors().
void setSpeed(int speed) {
  // FIX: Use explicit ledcWrite() instead of analogWrite() to avoid LEDC channel conflicts
  ledcWrite(ENA, speed);
  ledcWrite(ENB, speed);
}

void moveForward() {
  digitalWrite(IN1, MOTOR_A_FWD_1); digitalWrite(IN2, MOTOR_A_FWD_2);
  digitalWrite(IN3, MOTOR_B_FWD_1); digitalWrite(IN4, MOTOR_B_FWD_2);
}

// MOTOR POLARITY NOTE:
// Motor B (IN3/IN4) is physically mounted in the OPPOSITE direction to Motor A.
// This means its L298N signals are inverted:
//   Motor A forward  = IN1=HIGH, IN2=LOW
//   Motor B forward  = IN3=HIGH, IN4=LOW  (same signal, different physical result)
// Therefore for backward, Motor B needs the SAME HIGH/LOW pattern as forward,
// i.e., IN3=LOW, IN4=HIGH would make it go physically FORWARD — causing a turn.
// Fix: use IN3=HIGH, IN4=LOW for Motor B in reverse, matching its inverted wiring.
void moveBackward() {
  digitalWrite(IN1, !MOTOR_A_FWD_1); digitalWrite(IN2, !MOTOR_A_FWD_2); // Motor A: reverse
  digitalWrite(IN3, !MOTOR_B_FWD_1); digitalWrite(IN4, !MOTOR_B_FWD_2); // Motor B: reverse
}

void turnLeft() {
  digitalWrite(IN1, !MOTOR_A_FWD_1); digitalWrite(IN2, !MOTOR_A_FWD_2);
  digitalWrite(IN3, MOTOR_B_FWD_1);  digitalWrite(IN4, MOTOR_B_FWD_2);
}

void turnRight() {
  digitalWrite(IN1, MOTOR_A_FWD_1);  digitalWrite(IN2, MOTOR_A_FWD_2);
  digitalWrite(IN3, !MOTOR_B_FWD_1); digitalWrite(IN4, !MOTOR_B_FWD_2);
}

void stopMotors() {
  digitalWrite(IN1, LOW); digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW); digitalWrite(IN4, LOW);
  // FIX: Use ledcWrite() to match the explicit channel setup in setup()
  ledcWrite(ENA, 0);
  ledcWrite(ENB, 0);
}

int getStableFireIntensity() {
  int sum = 0;
  for (int i = 0; i < 5; i++) {
    sum += analogRead(FLAME_ANALOG_CENTER);
    delay(2);
  }
  return sum / 5;
}

// BUG FIX: Added explicit LOW pulse before trigger + kept 30ms timeout.
// Returns 400.0 cm on timeout/out-of-range instead of 0 to avoid false walls.
float getUltrasonicDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(4);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000); // 30ms timeout ≈ 5m range
  if (duration == 0) return 400.0; // No echo received — clear path
  float distance = duration * 0.034f / 2.0f;
  if (distance > 400) return 400.0;
  return distance;
}

// BUG FIX: sweepRadarLogic no longer calls delay(). It advances the angle
// only when called; the caller uses a millis() timer to control speed.
void sweepRadarLogic() {
  servoAngle += sweepStep;
  if (servoAngle >= 150 || servoAngle <= 30) {
    sweepStep = -sweepStep;
    servoAngle = constrain(servoAngle, 30, 150);
  }
  writeServo(servoAngle);
}

void writeServo(int angle) {
  // Map angle (0 to 180) to duty cycle for 50Hz (500us to 2400us pulse width)
  // 500us in a 20000us period (50Hz) is (500/20000)*65535 = 1638
  // 2400us in a 20000us period (50Hz) is (2400/20000)*65535 = 7864
  int duty = map(angle, 0, 180, 1638, 7864);
  ledcWrite(SERVO_PIN, duty);
}

// Highly persistent Wi-Fi connection setup
void setup_wifi() {
  Serial.println();
  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(ssid);

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.disconnect();
  delay(100);
  WiFi.begin(ssid, password);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    attempts++;

    // Force a fresh request if it fails after 20 attempts (10 seconds)
    if (attempts >= 20) {
      Serial.println("\nConnection timeout. Retrying WiFi.begin()...");
      WiFi.disconnect();
      delay(100);
      WiFi.begin(ssid, password);
      attempts = 0;
    }
  }

  Serial.println();
  Serial.print("WIFI CONNECTED - IP: ");
  Serial.println(WiFi.localIP());
  WiFi.setSleep(false); // Disable Wi-Fi sleep/power-save for maximum reliability and low latency
}

// Background Task for non-blocking HTTP Telemetry
void telemetryTask(void *pvParameters) {
  for (;;) {
    if (WiFi.status() == WL_CONNECTED) {
      float localWallDistance;
      int localFireIntensity;
      int localGasLevel;
      bool localFireVisible;
      bool localSmokeDetected;
      int localFlameL2;
      int localFlameL1;
      int localFlameC;
      int localFlameR1;
      int localFlameR2;
      unsigned long localInterval;

      // Copy shared variables under mutex
      if (xSemaphoreTake(telemetryMutex, portMAX_DELAY) == pdTRUE) {
        localWallDistance  = sharedWallDistance;
        localFireIntensity = sharedFireIntensity;
        localGasLevel      = sharedGasLevel;
        localFireVisible   = sharedFireVisible;
        localSmokeDetected = sharedSmokeDetected;
        localFlameL2       = sharedFlameL2;
        localFlameL1       = sharedFlameL1;
        localFlameC        = sharedFlameC;
        localFlameR1       = sharedFlameR1;
        localFlameR2       = sharedFlameR2;
        localInterval      = (sharedMode == "manual") ? 80 : telemetryInterval;
        xSemaphoreGive(telemetryMutex);
      } else {
        delay(10);
        continue;
      }

      HTTPClient http;
      http.setTimeout(3000);
      http.begin(serverUrl);
      http.addHeader("Content-Type", "application/json");

      String payload = "{\"distance\":"    + String(localWallDistance, 2)
                     + ",\"fire_intensity\":" + String(localFireIntensity)
                     + ",\"gas_level\":"   + String(localGasLevel)
                     + ",\"fire_detected\":" + (localFireVisible   ? "true" : "false")
                     + ",\"gas_leak\":"    + (localSmokeDetected ? "true" : "false")
                     + ",\"flame_l2\":"    + String(localFlameL2)
                     + ",\"flame_l1\":"    + String(localFlameL1)
                     + ",\"flame_c\":"     + String(localFlameC)
                     + ",\"flame_r1\":"    + String(localFlameR1)
                     + ",\"flame_r2\":"    + String(localFlameR2) + "}";

      int httpResponseCode = http.POST(payload);

      if (httpResponseCode > 0) {
        String responseBody = http.getString();
        
        StaticJsonDocument<256> doc;
        DeserializationError err = deserializeJson(doc, responseBody);
        if (!err) {
          if (xSemaphoreTake(telemetryMutex, portMAX_DELAY) == pdTRUE) {
            activeCamFireDetected = doc["cam_fire_detected"];
            fireDirection = doc["fire_direction"];
            sharedMode = doc["mode"].as<String>();
            if (doc.containsKey("command")) {
              activeManualCommand = doc["command"].as<String>();
            }
            xSemaphoreGive(telemetryMutex);
          }
        }
      }
      http.end();

      delay(localInterval);
    } else {
      delay(1000);
    }
  }
}
