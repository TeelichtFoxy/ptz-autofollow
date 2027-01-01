#define AppName "PTZ Autofollow"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef AppFileVersion
  #define AppFileVersion AppVersion
#endif
#ifndef InstallerFilename
  #define InstallerFilename "PTZ-RTSP-Autofollow-Setup-Windows-x64"
#endif

[Setup]
AppId={{D39D75B3-CF91-4E33-A7F8-E45C0482B4D7}
AppName={#AppName}
AppVersion={#AppVersion}
VersionInfoVersion={#AppFileVersion}
AppPublisher=TeelichtFoxy
DefaultDirName={localappdata}\Programs\PTZ RTSP Autofollow
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist
OutputBaseFilename={#InstallerFilename}
Compression=lzma2
SolidCompression=yes
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1
WizardStyle=modern
Uninstallable=yes

[Files]
Source: "..\dist\PTZ RTSP Autofollow\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\PTZ RTSP Autofollow.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\PTZ RTSP Autofollow.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Desktopverknüpfung erstellen"; GroupDescription: "Zusätzliche Verknüpfungen:"

[Run]
Filename: "{app}\PTZ RTSP Autofollow.exe"; Description: "{#AppName} starten"; Flags: postinstall nowait skipifsilent
