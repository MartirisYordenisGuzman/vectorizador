; Instalador de Windows (Inno Setup 6):  iscc /DVersion=v1.0.0 packaging\windows.iss
#ifndef Version
  #define Version "v1.0.0"
#endif

[Setup]
AppId={{5E0C7A52-1F7B-4C7E-9F0A-6A1B2C3D4E5F}
AppName=Vectorizador
AppVersion={#Version}
AppPublisher=Martiris Dev
DefaultDirName={autopf}\Vectorizador
DefaultGroupName=Vectorizador
LicenseFile=..\LICENSE
OutputDir=..
OutputBaseFilename=Vectorizador-windows-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\Vectorizador.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\Vectorizador\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Vectorizador"; Filename: "{app}\Vectorizador.exe"
Name: "{autodesktop}\Vectorizador"; Filename: "{app}\Vectorizador.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Vectorizador.exe"; Description: "{cm:LaunchProgram,Vectorizador}"; Flags: nowait postinstall skipifsilent
