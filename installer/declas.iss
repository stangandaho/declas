; Declas Installer Script (Inno Setup)

#ifndef MyAppVersion
  #define MyAppVersion "1.2.0"
#endif

#define MyAppName "Declas"
#define MyAppPublisher "Stanislas Gandaho"
#define MyAppURL "https://github.com/stangandaho/declas"
#define MyAppExeName "Declas.exe"

[Setup]
AppId={{A7F3C2D1-9B4E-4A6F-8C1D-DECLAS000001}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
OutputDir=Output
OutputBaseFilename=Declas_{#MyAppVersion}
SetupIconFile=..\icons\logo.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\LICENSE
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "..\dist\Declas\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
const
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{A7F3C2D1-9B4E-4A6F-8C1D-DECLAS000001}_is1';

{ Close Declas and remove the previous version before installing the new one.
  The uninstaller removes only the files it installed: downloaded models and
  settings stay. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Uninstaller: String;
  Code, Waited: Integer;
  Ran: Boolean;
begin
  Result := '';
  Ran := False;
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM {#MyAppExeName}', '', SW_HIDE, ewWaitUntilTerminated, Code);

  if RegQueryStringValue(HKCU, UninstallKey, 'UninstallString', Uninstaller) then
  begin
    Uninstaller := RemoveQuotes(Uninstaller);
    if FileExists(Uninstaller) then
      Ran := Exec(Uninstaller, '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART', '', SW_HIDE, ewWaitUntilTerminated, Code);
  end
  else if RegQueryStringValue(HKLM, UninstallKey, 'UninstallString', Uninstaller) then
  begin
    { An older install for all users: removing it needs administrator rights }
    Uninstaller := RemoveQuotes(Uninstaller);
    if FileExists(Uninstaller) then
      Ran := ShellExec('runas', Uninstaller, '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART', '', SW_HIDE, ewWaitUntilTerminated, Code);
  end;

  { The uninstaller finishes from a temporary copy: wait until it has removed itself }
  Waited := 0;
  while Ran and FileExists(Uninstaller) and (Waited < 60000) do
  begin
    Sleep(500);
    Waited := Waited + 500;
  end;
end;