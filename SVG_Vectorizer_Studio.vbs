Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = baseDir

localVenv = baseDir & "\.venv\Scripts\pythonw.exe"
altVenv = baseDir & "\venv\Scripts\pythonw.exe"
If fso.FileExists(localVenv) Then
    pywCmd = """" & localVenv & """"
ElseIf fso.FileExists(altVenv) Then
    pywCmd = """" & altVenv & """"
Else
    pywCmd = "pythonw.exe"
End If

guiScript = """" & baseDir & "\src\svg_vectorizer_gui.py"""
shell.Run pywCmd & " " & guiScript, 0, False
