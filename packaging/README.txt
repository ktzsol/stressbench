Stressbench
===========

Stressbench is a Windows CPU, memory, GPU and storage stress and benchmark tool with hardware telemetry.

Requirements
  - Windows 11 x64 and administrator rights (both stressbench.exe and stressbench-gui.exe ask for elevation).
  - Hardware telemetry (AMD CPU sensors, SPD, machine-check banks) needs the PawnIO driver 2.2.0 or newer
    (https://pawnio.eu/). The installer can download and install it for you; the portable zip cannot, so install
    PawnIO yourself. Without it Stressbench still runs, just without those sensors.

Use
  stressbench-gui.exe     graphical interface
  stressbench.exe --help  command line

Data
  Results and settings are stored in %LOCALAPPDATA%\Stressbench.

Plugins (optional)
  Put plugin DLLs in <install dir>\plugins\ (they are loaded only when that folder is writable by administrators
  only), or load one explicitly with --plugin <absolute path>.

Licence and sources
  See LICENSE.txt and THIRD-PARTY-NOTICES.txt. Source code: https://github.com/ktzsol/stressbench
