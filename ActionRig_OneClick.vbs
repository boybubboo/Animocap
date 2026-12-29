Option Explicit

Dim fso, shell, rootDir, viteCmd, venvPy, depsMarker, bridgeLog, webLog
Dim isFirstRun, bridgeUp, cmdBridge, cmdWeb, url, i, re, matches, content, ts

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

rootDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = rootDir

viteCmd = rootDir & "\node_modules\.bin\vite.cmd"
venvPy = rootDir & "\.actionmesh_venv\Scripts\python.exe"
depsMarker = rootDir & "\.actionmesh_venv\.deps_installed_v5"
bridgeLog = rootDir & "\bridge.log"
webLog = rootDir & "\web.log"

isFirstRun = (Not fso.FileExists(viteCmd)) Or (Not fso.FileExists(depsMarker)) Or (Not fso.FileExists(venvPy))

If isFirstRun Then
    ' Show the visible launcher only on the very first run so setup progress is clear.
    shell.Run """" & rootDir & "\start_actionrig.bat""", 1, False
    WScript.Quit 0
End If

' 1. Start the local RTX GPU bridge silently if port 8765 is not already listening
bridgeUp = (shell.Run("cmd /c netstat -ano | findstr "":8765 "" | findstr ""LISTENING""", 0, True) = 0)
If Not bridgeUp Then
    shell.Environment("PROCESS")("ACTIONMESH_BOOTSTRAPPED") = "1"
    cmdBridge = "cmd /c """"" & venvPy & """ """ & rootDir & "\local_bridge\actionrig_dual_bridge.py"" > """ & bridgeLog & """ 2>&1"""
    shell.Run cmdBridge, 0, False
End If

' 2. Start Vite silently and wait for the exact localhost port it chooses
If fso.FileExists(webLog) Then
    On Error Resume Next
    fso.DeleteFile webLog, True
    On Error GoTo 0
End If

cmdWeb = "cmd /c ""npm run dev > """ & webLog & """ 2>&1"""
shell.Run cmdWeb, 0, False

Set re = New RegExp
re.Pattern = "http://localhost:\d+"
re.IgnoreCase = True
re.Global = False

url = ""
For i = 1 To 40
    WScript.Sleep 300
    If fso.FileExists(webLog) Then
        On Error Resume Next
        Set ts = fso.OpenTextFile(webLog, 1, False)
        If Err.Number = 0 Then
            content = ts.ReadAll
            ts.Close
            Set matches = re.Execute(content)
            If matches.Count > 0 Then
                url = matches(0).Value
                Exit For
            End If
        End If
        Err.Clear
        On Error GoTo 0
    End If
Next

If url = "" Then
    url = "http://localhost:3000"
End If

shell.Run url, 1, False
