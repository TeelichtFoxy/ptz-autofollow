#ifndef AppVersion
  #error AppVersion is required
#endif
#ifndef AppFileVersion
  #error AppFileVersion is required
#endif
#ifndef PayloadName
  #error PayloadName is required
#endif
#ifndef InstallerFilename
  #error InstallerFilename is required
#endif
#ifndef DownloadBaseUrl
  #error DownloadBaseUrl is required
#endif

[Setup]
AppId={{BC0F6E40-6A9E-4B60-8F83-86A765EBE1C1}
AppName=PTZ Autofollow Online-Setup
AppVersion={#AppVersion}
VersionInfoVersion={#AppFileVersion}
AppPublisher=TeelichtFoxy
CreateAppDir=no
Uninstallable=no
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist
OutputBaseFilename={#InstallerFilename}
WizardStyle=modern
DisableWelcomePage=no
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableFinishedPage=yes

[Files]
Source: "..\dist\{#PayloadName}.exe"; Flags: dontcopy

[Code]
var
  DownloadPage: TDownloadWizardPage;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage('Setup-Dateien herunterladen',
    'Die benoetigten Dateien werden heruntergeladen und geprueft.', nil);
  DownloadPage.ShowBaseNameInsteadOfUrl := True;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  I, ResultCode: Integer;
  Parameters: String;
begin
  Result := '';
  DownloadPage.Clear;
#include "..\dist\windows-downloads.iss"
  DownloadPage.Show;
  try
    try
      DownloadPage.Download;
    except
      Result := 'Download fehlgeschlagen: ' + GetExceptionMessage;
      Log(Result);
    end;
  finally
    DownloadPage.Hide;
  end;
  if Result <> '' then
    exit;

  try
    ExtractTemporaryFile('{#PayloadName}.exe');
    Parameters := '';
    for I := 1 to ParamCount do
      Parameters := Parameters + ' "' + ParamStr(I) + '"';
    if not WizardSilent then
      WizardForm.Hide;
    try
      if not Exec(ExpandConstant('{tmp}\{#PayloadName}.exe'), Parameters,
        ExpandConstant('{tmp}'), SW_SHOWNORMAL, ewWaitUntilTerminated, ResultCode) then
        Result := 'Das eigentliche Setup konnte nicht gestartet werden: ' + SysErrorMessage(ResultCode)
      else if ResultCode <> 0 then
        Result := Format('Das eigentliche Setup wurde mit Fehlercode %d beendet.', [ResultCode]);
    finally
      if not WizardSilent then
        WizardForm.Show;
    end;
  except
    Result := 'Das eigentliche Setup konnte nicht vorbereitet werden: ' + GetExceptionMessage;
  end;
  if Result <> '' then
    Log(Result);
end;
