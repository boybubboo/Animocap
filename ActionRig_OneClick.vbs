Option Explicit

Dim fso, shell, rootDir, viteCmd, venvPy, depsMarker, bridgeLog, webLog
Dim isFirstRun, bridgeUp, webUp, cmdBridge, cmdWeb, appUrl, i

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

rootDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = rootDir

' Dedicated local port so ActionRig never collides with other apps on port 3000
appUrl = "http://localhost:3173"

viteCmd = rootDir & "\node_modules\.bin\vite.cmd"
venvPy = rootDir & "\.actionmesh_venv\Scripts\python.exe"
depsMarker = rootDir & "\.actionmesh_venv\.deps_installed_v5"
bridgeLog = rootDir & "\bridge.log"
webLog = rootDir & "\web.log"

isFirstRun = (Not fso.FileExists(viteCmd)) Or (Not fso.FileExists(depsMarker)) Or (Not fso.FileExists(venvPy))

If isFirstRun Then
    shell.Run """" & rootDir & "\start_actionrig.bat""", 1, False
    WScript.Quit 0
End If

' 1. Start the local RTX GPU bridge silently if port 8765 is not already listening
bridgeUp = (shell.Run("cmd /c netstat -ano | findstr "":8765 "" | findstr ""LISTENING""", 0, True) = 0)
If Not bridgeUp Then
    shell.Environment("PROCESS")("ACTIONMESH_BOOTSTRAPPED") = "1"
    shell.Environment("PROCESS")("PYTHONUNBUFFERED") = "1"
    cmdBridge = "cmd /c """"" & venvPy & """ -u """ & rootDir & "\local_bridge\actionrig_dual_bridge.py"" > """ & bridgeLog & """ 2>&1"""
    shell.Run cmdBridge, 0, False
End If

' 2. Start Vite silently on dedicated port 3173 if not already listening
webUp = (shell.Run("cmd /c netstat -ano | findstr "":3173 "" | findstr ""LISTENING""", 0, True) = 0)
If Not webUp Then
    cmdWeb = "cmd /c """"" & viteCmd & """ --port 3173 --strictPort --host 127.0.0.1 > """ & webLog & """ 2>&1"""
    shell.Run cmdWeb, 0, False

    ' Wait until port 3173 is listening before opening the browser (up to ~15s)
    For i = 1 To 50
        WScript.Sleep 300
        webUp = (shell.Run("cmd /c netstat -ano | findstr "":3173 "" | findstr ""LISTENING""", 0, True) = 0)
        If webUp Then Exit For
    Next
End If

shell.Run appUrl, 1, False
