# Ограничение частоты видеокарты (RTX 3070 Laptop) до 1200 МГц + автоприменение после перезагрузки.
# Запуск: PowerShell от имени администратора:  pwsh -File "D:\Cursor3\konspektor\gpu_limit\install_gpu_clock_task.ps1"
# Откат:  Unregister-ScheduledTask -TaskName 'GPU-limit-1200' -Confirm:$false ; nvidia-smi -rgc

$ErrorActionPreference = 'Stop'
$maxMhz = 1200
$name = 'GPU-limit-1200'
$oldName = 'GPU-limit-1400'  # прежняя задача с лимитом 1400 МГц: удаляем, иначе при старте сработают обе

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
         ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'Запустите PowerShell от имени администратора.' }

$smi = (Get-Command nvidia-smi).Source
$smiArgs = "-lgc 210,$maxMhz"

if (Get-ScheduledTask -TaskName $oldName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $oldName -Confirm:$false
}

# применить сейчас
& $smi -lgc "210,$maxMhz"

# применять при старте системы и при входе пользователя (с задержкой, чтобы драйвер успел подняться)
$t1 = New-ScheduledTaskTrigger -AtStartup
$t2 = New-ScheduledTaskTrigger -AtLogOn
$t1.Delay = 'PT30S'
$t2.Delay = 'PT15S'
$action = New-ScheduledTaskAction -Execute $smi -Argument $smiArgs
$principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 2)
Register-ScheduledTask -TaskName $name -Action $action -Trigger @($t1, $t2) -Principal $principal `
    -Settings $settings -Description "nvidia-smi $smiArgs" -Force | Out-Null

Get-ScheduledTask -TaskName $name | Select-Object TaskName, State
& $smi --query-gpu=clocks.max.gr --format=csv
Write-Host "Готово: задача '$name' создана, лимит $maxMhz МГц применён."
