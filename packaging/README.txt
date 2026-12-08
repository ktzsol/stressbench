Stressbench
===========

Stressbench is a Windows CPU, memory, GPU and storage stress and benchmark tool with hardware telemetry.

Requirements
  - Windows 11 x64 and administrator rights.
  - PawnIO driver 2.2.0 or newer for hardware sensors (https://pawnio.eu/). The installer can add it; with the
    portable zip, install it yourself.

Use
  stressbench-gui.exe     graphical interface
  stressbench.exe --help  command line

Data
  Results and settings are stored in %LOCALAPPDATA%\Stressbench.

Plugins (optional)
  Put plugin DLLs in <install dir>\plugins\ (the folder must be writable by administrators only), or use
  --plugin <absolute path>.

Licence and sources
  See LICENSE.txt and THIRD-PARTY-NOTICES.txt. Source code: https://github.com/ktzsol/stressbench
