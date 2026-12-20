; Stressbench installer (Inno Setup 7). Build it through packaging\build.ps1, which supplies the defines below.
; ASCII only. PawnIO_setup.exe is NOT shipped: it is downloaded at install time and checked against PawnIOSha256.

#ifndef AppVersion
  #error "AppVersion not defined: build with packaging\build.ps1"
#endif
#ifndef StageDir
  #error "StageDir not defined: build with packaging\build.ps1"
#endif
#ifndef RepoRoot
  #error "RepoRoot not defined: build with packaging\build.ps1"
#endif
#ifndef PawnIOUrl
  #error "PawnIOUrl not defined: build with packaging\build.ps1"
#endif
#ifndef PawnIOSha256
  #error "PawnIOSha256 not defined: build with packaging\build.ps1"
#endif

[Setup]
AppId={{6B0F3D52-7C1E-4A9B-9D84-5E2A1C7F30B1}
AppName=Stressbench
AppVersion={#AppVersion}
AppPublisher=Stressbench contributors
DefaultDirName={autopf}\Stressbench
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
PrivilegesRequired=admin
MinVersion=10.0.22000
LicenseFile={#RepoRoot}\LICENSE
#ifdef PawnIOTest
OutputBaseFilename=Stressbench-{#AppVersion}-setup-x64-pawniotest
#else
OutputBaseFilename=Stressbench-{#AppVersion}-setup-x64
#endif
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\stressbench-gui.exe
SetupIconFile={#RepoRoot}\crates\gui\assets\app-icon.ico
CloseApplications=yes

[Files]
; {app} stays admin-only on purpose (no [Dirs] Permissions): the plugin-folder check refuses writable folders.
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "pawnio"; Description: "Download and install the PawnIO driver 2.2.0 (required for hardware sensors)"; GroupDescription: "Hardware sensors:"; Check: PawnIONeeded

[Icons]
Name: "{autoprograms}\Stressbench"; Filename: "{app}\stressbench-gui.exe"
Name: "{autodesktop}\Stressbench"; Filename: "{app}\stressbench-gui.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\stressbench-gui.exe"; Description: "{cm:LaunchProgram,Stressbench}"; Flags: postinstall nowait skipifsilent runascurrentuser

[Code]
const
  PawnIOKey = 'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\PawnIO';
  PawnIOSetupName = 'PawnIO_setup.exe';
  PawnIOHome = 'https://pawnio.eu/';

var
  DownloadPage: TDownloadWizardPage;
  NeededKnown: Boolean;
  NeededValue: Boolean;
  Downloaded: Boolean;
  RebootNeeded: Boolean;

function PawnIONeeded: Boolean;
var
  S: String;
  Found: Int64;
begin
  if not NeededKnown then begin
    NeededKnown := True;
#ifdef PawnIOTest
    NeededValue := True;
#else
    NeededValue := True;
    if RegQueryStringValue(HKLM64, PawnIOKey, 'DisplayVersion', S) then begin
      Log('PawnIONeeded: read DisplayVersion = "' + S + '"');
      if StrToVersion(S, Found) then begin
        Log('PawnIONeeded: StrToVersion ok');
        NeededValue := ComparePackedVersion(Found, PackVersionComponents(2, 2, 0, 0)) < 0;
      end else
        Log('PawnIONeeded: StrToVersion failed, treating as needed');
    end else
      Log('PawnIONeeded: DisplayVersion not readable (key missing), treating as needed');
#endif
    if NeededValue then Log('PawnIONeeded: needed = True') else Log('PawnIONeeded: needed = False');
  end;
  Result := NeededValue;
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(SetupMessage(msgWizardPreparing), SetupMessage(msgPreparingDesc), nil);
  DownloadPage.ShowBaseNameInsteadOfUrl := True;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpReady) and WizardIsTaskSelected('pawnio') then begin
    DownloadPage.Clear;
    DownloadPage.Add('{#PawnIOUrl}', PawnIOSetupName, '{#PawnIOSha256}');
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
        Downloaded := True;
        Log('PawnIO setup downloaded and SHA-256 verified.');
      except
        Downloaded := False;
        Log('PawnIO download failed: ' + GetExceptionMessage);
        SuppressibleMsgBox('The PawnIO driver could not be downloaded or verified (' + GetExceptionMessage + ').' + #13#10 + #13#10 +
          'Stressbench will be installed without hardware sensors. Install PawnIO later from ' + PawnIOHome +
          '.', mbError, MB_OK, IDOK);
      end;
    finally
      DownloadPage.Hide;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if (CurStep = ssPostInstall) and Downloaded then begin
#ifdef PawnIOTest
    Log('PawnIOTest: stand-in, would run ' + ExpandConstant('{tmp}\' + PawnIOSetupName) + ' -install -silent');
#else
    if Exec(ExpandConstant('{tmp}\' + PawnIOSetupName), '-install -silent', '', SW_HIDE, ewWaitUntilTerminated, Code) then begin
      Log('PawnIO Exec: started, exit code ' + IntToStr(Code));
      if Code = 3010 then
        RebootNeeded := True
      else if Code <> 0 then
        SuppressibleMsgBox('PawnIO setup failed (code ' + IntToStr(Code) + '). Stressbench was installed without hardware sensors; ' +
          'install PawnIO from ' + PawnIOHome + '.', mbError, MB_OK, IDOK);
    end else begin
      Log('PawnIO Exec: not started, error ' + IntToStr(Code) + ' ' + SysErrorMessage(Code));
      SuppressibleMsgBox('PawnIO setup could not be started (' + SysErrorMessage(Code) + '). Stressbench was installed without ' +
        'hardware sensors; install PawnIO from ' + PawnIOHome + '.', mbError, MB_OK, IDOK);
    end;
#endif
  end;
end;

function NeedRestart: Boolean;
begin
  Result := RebootNeeded;
end;
