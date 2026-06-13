/*
 * Autonix / INSNAPERZ - Bluetooth Classic Connection Test
 * Minimal sketch to test serial controls from Android BT Car Controller apps
 * Requires the standard ESP32 BluetoothSerial library
 */

#include "BluetoothSerial.h"

// Check if Bluetooth is enabled in the configuration
#if !defined(CONFIG_BT_ENABLED) || !defined(CONFIG_BLUEDROID_ENABLED)
#error Bluetooth is not enabled! Please run configuration tools to enable it.
#endif

BluetoothSerial SerialBT;

void setup() {
  // Initialize hardware serial for debugging
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n--- ESP32 Bluetooth Classic Test ---");

  // Initialize Bluetooth Classic
  // This name will appear in your phone's paired devices list
  if (SerialBT.begin("INSNAPERZ_Rover")) {
    Serial.println("Bluetooth device active!");
    Serial.println("Device Name: INSNAPERZ_Rover");
    Serial.println("Awaiting connection from Android BT controller app...");
  } else {
    Serial.println("An error occurred initializing Bluetooth Classic.");
  }
}

void loop() {
  // Read incoming characters from the Bluetooth stream
  if (SerialBT.available()) {
    char cmd = SerialBT.read();

    // Log the raw character to the hardware serial monitor
    Serial.print("[BT READ] Code: '");
    Serial.print(cmd);
    Serial.print("' -> ");

    // Decode typical BT Car Controller keys
    switch (cmd) {
      case 'F':
        Serial.println("Command: FORWARD");
        break;
      case 'B':
        Serial.println("Command: BACKWARD");
        break;
      case 'L':
        Serial.println("Command: LEFT");
        break;
      case 'R':
        Serial.println("Command: RIGHT");
        break;
      case 'S':
        Serial.println("Command: STOP");
        break;
      default:
        Serial.println("Command: UNKNOWN / OTHER");
        break;
    }
  }
  
  delay(10); // Small delay to avoid CPU pinning
}
