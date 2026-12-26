<!-- page 1 -->

# Example Ultrasonic Bath — Operator Manual

## 1. About This Manual

This is a synthetic sample document for semicap-kb. It is written by hand so the
repository can ship a runnable example without any third-party manual.

The manual describes an example ultrasonic cleaning bath, its panel, and its
alarm codes.

<!-- page 2 -->

## 2. Safety

### 2.1 Hot Liquid

The bath may hold liquid at 60 C. Always wear gloves when the heater lamp is on.

### 2.2 Electrical

Switch off the main breaker before removing the rear cover.

<!-- page 3 -->

## 3. Alarm Codes

### 3.1 Alarm E01 — RAM Check Failed

When the display shows E01, the controller RAM check failed. Cause: the
controller board is faulty. Corrective action: replace the controller board.
The heater is disabled while E01 is displayed.

### 3.2 Alarm E02 — Low Liquid Level

When the display shows E02, the liquid level is below the low-level sensor.
Cause: the tank is not filled, or the drain valve is open. Corrective action:
fill the tank and close the drain valve. The heater is disabled while E02 is
displayed.

<!-- page 4 -->

## 4. Display Messages

The table below lists the operator display messages and their meaning.

<html><body><table border="1"><tr><td>Message</td><td>Meaning</td><td>Operator action</td></tr><tr><td>READY</td><td>The bath is at the set temperature.</td><td>None.</td></tr><tr><td>HEAT</td><td>The heater is on.</td><td>Wait until READY appears.</td></tr><tr><td>COOL</td><td>The bath is above the set temperature.</td><td>Wait until READY appears.</td></tr><tr><td>E01</td><td>Controller RAM check failed.</td><td>Replace the controller board.</td></tr><tr><td>E02</td><td>Liquid level is low.</td><td>Fill the tank and close the drain valve.</td></tr><tr><td>E03</td><td>Temperature sensor open circuit.</td><td>Check the sensor connector.</td></tr><tr><td>E04</td><td>Temperature sensor short circuit.</td><td>Replace the temperature sensor.</td></tr><tr><td>E05</td><td>Heater over temperature.</td><td>Let the bath cool down before restarting.</td></tr><tr><td>E06</td><td>Drain valve is open.</td><td>Close the drain valve.</td></tr><tr><td>E07</td><td>Ultrasonic generator not ready.</td><td>Wait for the generator to finish its self test.</td></tr><tr><td>E08</td><td>Ultrasonic generator fault.</td><td>Replace the ultrasonic generator.</td></tr><tr><td>E09</td><td>Cover interlock open.</td><td>Close the safety cover.</td></tr><tr><td>E10</td><td>Liquid level sensor fault.</td><td>Replace the liquid level sensor.</td></tr><tr><td>E11</td><td>Heater relay welded.</td><td>Replace the heater relay.</td></tr><tr><td>E12</td><td>Main breaker tripped.</td><td>Reset the main breaker.</td></tr><tr><td>E13</td><td>Fan fault.</td><td>Replace the cooling fan.</td></tr><tr><td>E14</td><td>Keypad not responding.</td><td>Check the keypad cable.</td></tr><tr><td>E15</td><td>Temperature setpoint out of range.</td><td>Set the temperature between 20 C and 80 C.</td></tr><tr><td>E16</td><td>Communication error.</td><td>Check the cable between panel and controller.</td></tr></table></body></html>

<!-- page 5 -->

## 5. Specifications

Model: EX-200. Tank volume: 18 L. Temperature range: 20 C to 80 C.
Ultrasonic frequency: 40 kHz.
