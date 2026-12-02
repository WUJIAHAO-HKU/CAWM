param([string]$InputFile,[string]$OutputFile)
$ErrorActionPreference = 'Stop'
$wordApp = $null
$wordDoc = $null
$beforePids = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
$ownedPids = @()
Add-Type @'
using System;using System.Text;using System.Runtime.InteropServices;
public class HandoffWordPrompt {
public delegate bool CB(IntPtr h,IntPtr x);
[DllImport("user32.dll")] static extern bool EnumWindows(CB c,IntPtr x);
[DllImport("user32.dll")] static extern bool EnumChildWindows(IntPtr h,CB c,IntPtr x);
[DllImport("user32.dll")] static extern int GetWindowText(IntPtr h,StringBuilder b,int n);
[DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h,out uint p);
[DllImport("user32.dll")] static extern bool PostMessage(IntPtr h,uint m,IntPtr w,IntPtr l);
static string T(IntPtr h){var b=new StringBuilder(2048);GetWindowText(h,b,2048);return b.ToString();}
public static void Dismiss(int[] owners){EnumWindows((h,x)=>{uint p;GetWindowThreadProcessId(h,out p);if(Array.IndexOf(owners,(int)p)>=0){bool match=false;IntPtr no=IntPtr.Zero;EnumChildWindows(h,(c,y)=>{var t=T(c);if(t.Contains("默认程序")||t.Contains("default program"))match=true;if(t=="否(&N)"||t=="&No")no=c;return true;},IntPtr.Zero);if(match&&no!=IntPtr.Zero)PostMessage(no,0x00F5,IntPtr.Zero,IntPtr.Zero);}return true;},IntPtr.Zero);}
}
'@
function Invoke-WordRetry([scriptblock]$Operation) {
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        try { return (& $Operation) }
        catch {
            [HandoffWordPrompt]::Dismiss([int[]]$ownedPids)
            if ($attempt -eq 19) { throw }
            Start-Sleep -Milliseconds 500
        }
    }
}
try {
    $wordApp = New-Object -ComObject Word.Application
    $ownedPids = @(Get-Process WINWORD | Where-Object { $_.Id -notin $beforePids } | Select-Object -ExpandProperty Id)
    Invoke-WordRetry { $wordApp.Visible = $false }
    Invoke-WordRetry { $wordApp.DisplayAlerts = 0 }
    Invoke-WordRetry { $wordApp.AutomationSecurity = 3 }
    $wordDoc = Invoke-WordRetry { $wordApp.Documents.Open($InputFile, $false, $true) }
    Invoke-WordRetry { $wordDoc.Repaginate() }
    Invoke-WordRetry { $wordDoc.ExportAsFixedFormat($OutputFile, 17) }
} finally {
    if ($null -ne $wordDoc) { try { Invoke-WordRetry { $wordDoc.Close($false) } } catch { Write-Warning $_ } }
    if ($null -ne $wordApp) { try { Invoke-WordRetry { $wordApp.Quit() } } catch { Write-Warning $_ } }
}
